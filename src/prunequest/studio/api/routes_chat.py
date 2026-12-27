"""
Persistent single-slot model session, SSE streaming chat, chat-template preview,
and Model Battle preference-voting API routes (#234).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from prunequest.studio.api.routes_export import (
    _DEVICE_RE,
    _ensure_no_active_job,
    _resolve_checkpoint_path,
    _resolve_device,
    _resolve_run_metadata,
)
from prunequest.studio.api.routes_runs import _resolve_run
from prunequest.studio.schemas import (
    ChatStreamRequest,
    ChatVoteRequest,
)
from prunequest.studio.security import sanitize_sensitive_data, validate_safe_path
from prunequest.studio.workers import JobManager
from prunequest.studio.workers.model_session import (
    ModelSessionManager,
    SessionBusyError,
    _default_hf_loader,
    _default_hf_streamer,
    render_chat_messages,
)

router = APIRouter(tags=["chat"])

PRESET_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "explain-pruning",
        "label": "Explain Pruning",
        "prompt": "Explain structured neural network pruning in two clear sentences.",
    },
    {
        "id": "math-reasoning",
        "label": "Math Reasoning",
        "prompt": "A store discounts a $80 jacket by 25%, then adds 10% sales tax. What is the final price? Show the steps.",
    },
    {
        "id": "code-python",
        "label": "Python Function",
        "prompt": "Write a concise Python function `is_palindrome(text: str) -> bool` that ignores case and non-alphanumeric characters.",
    },
    {
        "id": "summarize",
        "label": "Summarization",
        "prompt": "Summarize in three bullet points why KV-cache size matters for long-context LLM inference.",
    },
    {
        "id": "json-format",
        "label": "Structured JSON",
        "prompt": "Return only valid JSON with keys `model`, `technique`, and `benefit` describing structured MLP pruning.",
    },
]

_VOTES_FILENAME = "prompt_battle_votes.jsonl"


def _sse_frame(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _read_votes(run_dir: Path) -> List[Dict[str, Any]]:
    votes_path = Path(validate_safe_path(str(run_dir / _VOTES_FILENAME), str(run_dir)))
    if not votes_path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    try:
        for line in votes_path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                records.append(json.loads(text))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return records


def _summarize_votes(votes: List[Dict[str, Any]]) -> Dict[str, int]:
    tally = {"pruned": 0, "baseline": 0, "tie": 0, "both_bad": 0, "total": 0}
    for vote in votes:
        winner = str(vote.get("winner", ""))
        if winner in ("pruned", "baseline", "tie", "both_bad"):
            tally[winner] += 1
            tally["total"] += 1
    return tally


def _load_model_for_session(model_ref: str, device: str):
    """Indirection hook for tests."""
    return _default_hf_loader(model_ref, device)


def _stream_tokens_from_model(
    model: Any,
    tokenizer: Any,
    device: str,
    rendered_prompt: str,
    max_new_tokens: int,
    temperature: float,
    cancel_event: threading.Event,
):
    """Indirection hook for tests."""
    return _default_hf_streamer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        rendered_prompt=rendered_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        cancel_event=cancel_event,
    )


@router.get("/api/v1/models/session")
def get_model_session_status():
    """Returns status and TTL countdown for the single-slot persistent model session."""
    return ModelSessionManager().get_status()


@router.post("/api/v1/models/session/unload")
def unload_model_session():
    """Explicitly unloads the cached model and frees VRAM/RAM."""
    try:
        return ModelSessionManager().unload(allow_if_busy=False)
    except SessionBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/v1/models/session/cancel")
def cancel_model_session_stream(stream_id: Optional[str] = None):
    """Requests immediate cooperative stop for the active streaming generation."""
    cancelled = ModelSessionManager().cancel_active(stream_id=stream_id)
    return {"cancelled": cancelled, "session": ModelSessionManager().get_status()}


@router.get("/api/v1/runs/{run_id}/chat/presets")
def get_chat_presets(run_id: str):
    """Returns built-in preset evaluation prompts and session metadata for a run."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    best_checkpoint, model_id = _resolve_run_metadata(run_dir, job)
    ckpt_available = bool(best_checkpoint and Path(best_checkpoint).expanduser().exists())
    return {
        "run_id": run_id,
        "model_id": model_id,
        "checkpoint_available": ckpt_available,
        "presets": PRESET_PROMPTS,
        "session": ModelSessionManager().get_status(),
    }


@router.get("/api/v1/runs/{run_id}/chat/votes")
def get_chat_votes(run_id: str):
    """Returns persisted Model Battle preference votes and aggregate tally for a run."""
    mgr = JobManager()
    run_dir, _ = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    votes = _read_votes(run_dir)
    return {
        "run_id": run_id,
        "tally": _summarize_votes(votes),
        "votes": votes[-25:],
    }


@router.post("/api/v1/runs/{run_id}/chat/votes")
def record_chat_vote(run_id: str, req: ChatVoteRequest):
    """Persists a Model Battle preference vote inside the run directory."""
    mgr = JobManager()
    run_dir, _ = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    votes_path = Path(validate_safe_path(str(run_dir / _VOTES_FILENAME), str(run_dir)))
    entry = sanitize_sensitive_data(
        {
            "vote_id": f"vote_{uuid.uuid4().hex[:10]}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prompt": req.prompt.strip()[:1000],
            "winner": req.winner,
            "pruned_tokens": req.pruned_tokens,
            "baseline_tokens": req.baseline_tokens,
            "pruned_tokens_per_sec": req.pruned_tokens_per_sec,
            "baseline_tokens_per_sec": req.baseline_tokens_per_sec,
        }
    )
    with votes_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    votes = _read_votes(run_dir)
    return {
        "run_id": run_id,
        "vote": entry,
        "tally": _summarize_votes(votes),
    }


@router.post("/api/v1/runs/{run_id}/chat/stream")
async def stream_chat(run_id: str, req: ChatStreamRequest, request: Request):
    """
    Streams tokens via SSE from the persistent single-slot model session.
    In `battle` mode, runs pruned then baseline sequentially so single-GPU VRAM stays bounded.
    """
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    _ensure_no_active_job(mgr, job)

    if not req.messages or not any(m.content.strip() for m in req.messages):
        raise HTTPException(status_code=400, detail="At least one non-empty message is required.")
    if not _DEVICE_RE.match(req.device.strip().lower()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{req.device}'. Use auto, cpu, mps, or cuda[:index].",
        )

    recorded_checkpoint, model_id = _resolve_run_metadata(run_dir, job)
    targets: List[tuple[str, str]] = []
    if req.mode in ("pruned", "battle"):
        checkpoint_path = _resolve_checkpoint_path(run_dir, mgr.runs_root, recorded_checkpoint, None)
        targets.append(("pruned", str(checkpoint_path)))
    if req.mode in ("baseline", "battle"):
        if not model_id:
            if req.mode == "baseline":
                raise HTTPException(status_code=404, detail="Baseline model_id is not recorded for this run.")
        else:
            targets.append(("baseline", model_id))

    session_mgr = ModelSessionManager()
    try:
        stream_id, cancel_event = session_mgr.begin_stream()
    except SessionBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    messages_payload = [{"role": m.role, "content": m.content} for m in req.messages]

    async def event_generator():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[tuple[str, Dict[str, Any]]]] = asyncio.Queue()

        def _emit(event: str, payload: Dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event, payload))

        def _worker() -> None:
            try:
                target_device = _resolve_device(req.device)
                for slot_name, model_ref in targets:
                    if cancel_event.is_set():
                        _emit(
                            "slot_done",
                            {
                                "slot": slot_name,
                                "model_ref": model_ref,
                                "output_text": "",
                                "latency_ms": 0.0,
                                "first_token_ms": None,
                                "tokens_generated": 0,
                                "tokens_per_sec": 0.0,
                                "cache_hit": False,
                                "template_used": False,
                                "cancelled": True,
                                "error": None,
                            },
                        )
                        continue

                    t0 = time.perf_counter()
                    first_token_ms: Optional[float] = None
                    parts: List[str] = []
                    token_chunks = 0
                    cache_hit = False
                    used_template = False

                    try:
                        _emit(
                            "session",
                            {
                                "stream_id": stream_id,
                                "mode": req.mode,
                                "slot": slot_name,
                                "model_ref": model_ref,
                                "phase": "loading",
                                "cache_hit": False,
                            },
                        )
                        loaded_slot, cache_hit = session_mgr.ensure_loaded(
                            model_ref=model_ref,
                            device=target_device,
                            ttl_sec=req.ttl_sec,
                            loader=_load_model_for_session,
                        )
                        _emit(
                            "session",
                            {
                                "stream_id": stream_id,
                                "mode": req.mode,
                                "slot": slot_name,
                                "model_ref": model_ref,
                                "phase": "generating",
                                "cache_hit": cache_hit,
                            },
                        )
                        rendered_prompt, used_template = render_chat_messages(
                            loaded_slot.tokenizer,
                            messages_payload,
                            system_prompt=req.system_prompt,
                            use_chat_template=req.use_chat_template,
                            chat_template=req.chat_template,
                        )
                        for chunk in _stream_tokens_from_model(
                            model=loaded_slot.model,
                            tokenizer=loaded_slot.tokenizer,
                            device=target_device,
                            rendered_prompt=rendered_prompt,
                            max_new_tokens=req.max_new_tokens,
                            temperature=req.temperature,
                            cancel_event=cancel_event,
                        ):
                            if cancel_event.is_set():
                                break
                            if first_token_ms is None:
                                first_token_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                            safe_chunk = str(sanitize_sensitive_data(chunk))
                            parts.append(safe_chunk)
                            token_chunks += 1
                            _emit("token", {"slot": slot_name, "text": safe_chunk})

                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        tps = round(token_chunks / max(elapsed_ms / 1000.0, 1e-6), 2)
                        _emit(
                            "slot_done",
                            {
                                "slot": slot_name,
                                "model_ref": model_ref,
                                "output_text": "".join(parts),
                                "latency_ms": elapsed_ms,
                                "first_token_ms": first_token_ms,
                                "tokens_generated": token_chunks,
                                "tokens_per_sec": tps,
                                "cache_hit": cache_hit,
                                "template_used": used_template,
                                "cancelled": cancel_event.is_set(),
                                "error": None,
                            },
                        )
                    except Exception as exc:
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        err_msg = str(sanitize_sensitive_data(str(exc)))
                        _emit("error", {"slot": slot_name, "message": err_msg})
                        _emit(
                            "slot_done",
                            {
                                "slot": slot_name,
                                "model_ref": model_ref,
                                "output_text": "".join(parts),
                                "latency_ms": elapsed_ms,
                                "first_token_ms": first_token_ms,
                                "tokens_generated": token_chunks,
                                "tokens_per_sec": 0.0,
                                "cache_hit": cache_hit,
                                "template_used": used_template,
                                "cancelled": cancel_event.is_set(),
                                "error": err_msg,
                            },
                        )
            except Exception as exc:
                err_msg = str(sanitize_sensitive_data(str(exc)))
                _emit("error", {"slot": "session", "message": err_msg})
            finally:
                session_mgr.end_stream(stream_id)
                _emit(
                    "done",
                    {
                        "stream_id": stream_id,
                        "cancelled": cancel_event.is_set(),
                        "session": session_mgr.get_status(),
                    },
                )
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker = threading.Thread(target=_worker, daemon=True, name=f"ChatStream-{stream_id}")
        worker.start()

        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                if item is None:
                    break
                ev_name, payload = item
                yield _sse_frame(ev_name, payload)
        finally:
            cancel_event.set()
            worker.join(timeout=5.0)
            session_mgr.end_stream(stream_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
