"""
Single-slot persistent GPU model session manager with TTL auto-eviction,
chat-template rendering, and cancellable token streaming (#234).
"""

from __future__ import annotations

import gc
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

DEFAULT_SESSION_TTL_SEC = 900  # 15 minutes


def _env_default_ttl() -> int:
    raw = os.environ.get("PRUNEQUEST_MODEL_SESSION_TTL_SEC", "").strip()
    if raw.isdigit():
        return max(30, min(3600, int(raw)))
    return DEFAULT_SESSION_TTL_SEC


class SessionBusyError(RuntimeError):
    """Raised when attempting to load, unload, or stream while generation is active."""


@dataclass
class _LoadedModelSlot:
    model_ref: str
    device: str
    dtype: str
    model: Any
    tokenizer: Any
    loaded_at: float
    last_used_at: float
    ttl_sec: int
    has_chat_template: bool = False


@dataclass
class _ActiveGeneration:
    stream_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)


def _release_torch_memory(model: Any = None, tokenizer: Any = None) -> None:
    """Releases Python references and empties CUDA cache when PyTorch is installed."""
    del model
    del tokenizer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _default_hf_loader(model_ref: str, device: str) -> tuple[Any, Any, str]:
    """Loads a local or Hugging Face causal LM and tokenizer strictly with trust_remote_code=False."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_name = "bfloat16" if device.startswith("cuda") else "float32"
    torch_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        torch_dtype=torch_dtype,
        trust_remote_code=False,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, dtype_name


def render_chat_messages(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    *,
    system_prompt: Optional[str] = None,
    use_chat_template: bool = True,
    chat_template: Optional[str] = None,
) -> tuple[str, bool]:
    """
    Renders chat messages using the tokenizer's chat template when enabled and available.
    Returns (rendered_prompt, used_chat_template).
    """
    normalized: List[Dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        has_system = any(m.get("role") == "system" for m in messages)
        if not has_system:
            normalized.append({"role": "system", "content": system_prompt.strip()})
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if role not in ("system", "user", "assistant"):
            role = "user"
        normalized.append({"role": role, "content": content})

    if use_chat_template and tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        has_template = bool(getattr(tokenizer, "chat_template", None)) or bool(chat_template)
        if has_template:
            kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if chat_template:
                kwargs["chat_template"] = chat_template
            rendered = tokenizer.apply_chat_template(normalized, **kwargs)
            return str(rendered), True

    # Single-turn plain prompt fallback preserves exact user input when no template exists.
    if len(normalized) == 1 and normalized[0]["role"] == "user":
        return normalized[0]["content"], False

    lines: List[str] = []
    for msg in normalized:
        label = msg["role"].capitalize()
        lines.append(f"{label}: {msg['content']}")
    lines.append("Assistant:")
    return "\n".join(lines), False


def _default_hf_streamer(
    model: Any,
    tokenizer: Any,
    device: str,
    rendered_prompt: str,
    max_new_tokens: int,
    temperature: float,
    cancel_event: threading.Event,
) -> Iterator[str]:
    """Streams decoded tokens from a loaded HF causal LM with cooperative stopping."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    class _CancelCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs) -> bool:  # noqa: ARG002
            return cancel_event.is_set()

    inputs = tokenizer(rendered_prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs: Dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "streamer": streamer,
        "stopping_criteria": StoppingCriteriaList([_CancelCriteria()]),
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    worker_error: list[BaseException] = []

    def _run_generate() -> None:
        try:
            with torch.inference_mode():
                model.generate(**gen_kwargs)
        except BaseException as exc:  # pragma: no cover - propagated to caller
            worker_error.append(exc)
            streamer.end()

    thread = threading.Thread(target=_run_generate, daemon=True, name="ModelSessionGenerate")
    thread.start()
    try:
        for chunk in streamer:
            if chunk:
                yield chunk
            if cancel_event.is_set():
                break
    finally:
        cancel_event.set()
        thread.join(timeout=5.0)
    if worker_error:
        raise worker_error[0]


class ModelSessionManager:
    """Thread-safe singleton caching a single loaded model slot with idle TTL eviction."""

    _instance: Optional["ModelSessionManager"] = None
    _class_lock = threading.Lock()

    def __new__(cls):
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        with self._class_lock:
            if self._initialized:
                return
            self._lock = threading.Lock()
            self._slot: Optional[_LoadedModelSlot] = None
            self._timer: Optional[threading.Timer] = None
            self._active_gen: Optional[_ActiveGeneration] = None
            self._initialized = True

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _schedule_eviction_locked(self, ttl_sec: int) -> None:
        self._cancel_timer_locked()
        timer = threading.Timer(float(ttl_sec), self._on_ttl_expired)
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _on_ttl_expired(self) -> None:
        model = None
        tokenizer = None
        with self._lock:
            if self._slot is None or self._active_gen is not None:
                if self._slot is not None:
                    self._schedule_eviction_locked(min(30, self._slot.ttl_sec))
                return
            idle = time.monotonic() - self._slot.last_used_at
            if idle < self._slot.ttl_sec:
                self._schedule_eviction_locked(max(1, int(self._slot.ttl_sec - idle) + 1))
                return
            model = self._slot.model
            tokenizer = self._slot.tokenizer
            self._slot = None
            self._cancel_timer_locked()
        _release_torch_memory(model, tokenizer)

    def _status_locked(self) -> Dict[str, Any]:
        slot = self._slot
        if slot is None:
            return {
                "loaded": False,
                "model_ref": None,
                "device": None,
                "dtype": None,
                "idle_sec": 0.0,
                "ttl_sec": _env_default_ttl(),
                "expires_in_sec": 0.0,
                "busy": self._active_gen is not None,
                "stream_id": self._active_gen.stream_id if self._active_gen else None,
                "has_chat_template": False,
            }
        idle = max(0.0, time.monotonic() - slot.last_used_at)
        expires_in = max(0.0, slot.ttl_sec - idle)
        return {
            "loaded": True,
            "model_ref": slot.model_ref,
            "device": slot.device,
            "dtype": slot.dtype,
            "idle_sec": round(idle, 1),
            "ttl_sec": slot.ttl_sec,
            "expires_in_sec": round(expires_in, 1),
            "busy": self._active_gen is not None,
            "stream_id": self._active_gen.stream_id if self._active_gen else None,
            "has_chat_template": slot.has_chat_template,
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns current single-slot session state, lazily evicting expired idle models."""
        evicted_model = None
        evicted_tokenizer = None
        with self._lock:
            if self._slot is not None and self._active_gen is None:
                if time.monotonic() - self._slot.last_used_at >= self._slot.ttl_sec:
                    evicted_model = self._slot.model
                    evicted_tokenizer = self._slot.tokenizer
                    self._slot = None
                    self._cancel_timer_locked()
            status = self._status_locked()
        if evicted_model is not None or evicted_tokenizer is not None:
            _release_torch_memory(evicted_model, evicted_tokenizer)
        return status

    def is_busy(self) -> bool:
        with self._lock:
            return self._active_gen is not None

    def begin_stream(self, stream_id: Optional[str] = None) -> tuple[str, threading.Event]:
        """Reserves the single-slot session for an active streaming request."""
        with self._lock:
            if self._active_gen is not None:
                raise SessionBusyError(
                    f"Model session is busy with active stream '{self._active_gen.stream_id}'."
                )
            sid = stream_id or f"chat_{uuid.uuid4().hex[:10]}"
            gen = _ActiveGeneration(stream_id=sid)
            self._active_gen = gen
            return sid, gen.cancel_event

    def end_stream(self, stream_id: str) -> None:
        with self._lock:
            if self._active_gen is not None and self._active_gen.stream_id == stream_id:
                self._active_gen = None
                if self._slot is not None:
                    self._slot.last_used_at = time.monotonic()
                    self._schedule_eviction_locked(self._slot.ttl_sec)

    def cancel_active(self, stream_id: Optional[str] = None) -> bool:
        """Signals cooperative cancellation to the active streaming generation."""
        with self._lock:
            if self._active_gen is None:
                return False
            if stream_id is not None and self._active_gen.stream_id != stream_id:
                return False
            self._active_gen.cancel_event.set()
            return True

    def ensure_loaded(
        self,
        model_ref: str,
        device: str,
        *,
        ttl_sec: Optional[int] = None,
        loader: Optional[Callable[[str, str], tuple[Any, Any, str]]] = None,
    ) -> tuple[_LoadedModelSlot, bool]:
        """
        Ensures `(model_ref, device)` is loaded in the single session slot.
        Returns `(slot, cache_hit)`. Evicts any previous slot before loading a new one.
        """
        effective_ttl = max(30, min(3600, int(ttl_sec))) if ttl_sec is not None else _env_default_ttl()
        evicted_model = None
        evicted_tokenizer = None
        with self._lock:
            if self._slot is not None and self._slot.model_ref == model_ref and self._slot.device == device:
                now = time.monotonic()
                if now - self._slot.last_used_at < self._slot.ttl_sec:
                    self._slot.last_used_at = now
                    self._slot.ttl_sec = effective_ttl
                    self._schedule_eviction_locked(effective_ttl)
                    return self._slot, True
            if self._slot is not None:
                evicted_model = self._slot.model
                evicted_tokenizer = self._slot.tokenizer
                self._slot = None
                self._cancel_timer_locked()

        if evicted_model is not None or evicted_tokenizer is not None:
            _release_torch_memory(evicted_model, evicted_tokenizer)

        load_fn = loader or _default_hf_loader
        model, tokenizer, dtype_name = load_fn(model_ref, device)
        now = time.monotonic()
        slot = _LoadedModelSlot(
            model_ref=model_ref,
            device=device,
            dtype=dtype_name,
            model=model,
            tokenizer=tokenizer,
            loaded_at=now,
            last_used_at=now,
            ttl_sec=effective_ttl,
            has_chat_template=bool(getattr(tokenizer, "chat_template", None)),
        )
        with self._lock:
            self._slot = slot
            self._schedule_eviction_locked(effective_ttl)
        return slot, False

    def unload(self, *, allow_if_busy: bool = False) -> Dict[str, Any]:
        """Unloads the cached model and frees GPU/CPU memory."""
        model = None
        tokenizer = None
        with self._lock:
            if self._active_gen is not None and not allow_if_busy:
                raise SessionBusyError(
                    f"Cannot unload model while stream '{self._active_gen.stream_id}' is active. Stop generation first."
                )
            had_model = self._slot is not None
            if self._slot is not None:
                model = self._slot.model
                tokenizer = self._slot.tokenizer
                self._slot = None
            self._cancel_timer_locked()
            status = self._status_locked()
        if had_model:
            _release_torch_memory(model, tokenizer)
        return {"unloaded": had_model, "session": status}

    def unload_if_idle(self) -> bool:
        """Best-effort unload before exclusive GPU tasks (export/optimization)."""
        try:
            res = self.unload(allow_if_busy=False)
            return bool(res["unloaded"])
        except SessionBusyError:
            return False

    def reset(self) -> None:
        """Resets singleton state (used by unit tests)."""
        model = None
        tokenizer = None
        with self._lock:
            self._cancel_timer_locked()
            if self._active_gen is not None:
                self._active_gen.cancel_event.set()
            self._active_gen = None
            if self._slot is not None:
                model = self._slot.model
                tokenizer = self._slot.tokenizer
                self._slot = None
        if model is not None or tokenizer is not None:
            _release_torch_memory(model, tokenizer)
