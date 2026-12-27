"""
OpenAI-compatible local serving endpoints (`/v1/models`, `/v1/chat/completions`)
and hashed local API key management routes (`/api/v1/serving/keys`) (#235).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from prunequest.runs import RunManager
from prunequest.studio.api import routes_chat
from prunequest.studio.api.routes_export import _DEVICE_RE, _ensure_no_active_job, _resolve_device
from prunequest.studio.schemas import (
    ApiKeyCreateRequest,
    OpenAIChatCompletionRequest,
)
from prunequest.studio.security import sanitize_sensitive_data
from prunequest.studio.security.api_keys import ApiKeyStore
from prunequest.studio.workers import JobManager
from prunequest.studio.workers.model_session import (
    ModelSessionManager,
    SessionBusyError,
    render_chat_messages,
)

router = APIRouter(tags=["openai-serving"])


def _key_store(mgr: JobManager) -> ApiKeyStore:
    return ApiKeyStore.for_runs_root(mgr.runs_root)


def _require_api_key(request: Request, mgr: JobManager) -> Dict[str, Any]:
    auth_header = request.headers.get("authorization")
    verified = _key_store(mgr).verify_bearer(auth_header)
    if verified is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Create one under /api/v1/serving/keys and send 'Authorization: Bearer sk-pq-...'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return verified


def _list_servable_checkpoints(mgr: JobManager) -> List[Dict[str, Any]]:
    """Lists verified pruned checkpoints confined to `runs_root`."""
    root = Path(mgr.runs_root).expanduser().resolve()
    items: List[Dict[str, Any]] = []
    for summary in RunManager.list_runs(runs_root=str(root)):
        run_dir = Path(summary.run_dir).expanduser().resolve()
        if run_dir.parent != root or summary.status != "completed":
            continue
        if not summary.best_checkpoint:
            continue
        ckpt_path = Path(summary.best_checkpoint).expanduser().resolve()
        if not ckpt_path.exists():
            continue
        if not (ckpt_path.is_relative_to(run_dir) or ckpt_path.is_relative_to(root)):
            continue
        created_ts = int(time.time())
        if summary.created_at:
            try:
                created_ts = int(datetime.fromisoformat(summary.created_at.replace("Z", "+00:00")).timestamp())
            except ValueError:
                pass
        items.append(
            {
                "id": summary.run_id,
                "object": "model",
                "created": created_ts,
                "owned_by": "prunequest",
                "checkpoint_path": str(ckpt_path),
                "metadata": {
                    "model_id": summary.model_id,
                    "strategy": summary.strategy,
                    "benchmark": summary.benchmark,
                    "compression_pct": summary.compression_pct,
                    "accuracy_retention_pct": summary.accuracy_retention_pct,
                },
            }
        )
    return items


def _resolve_servable_model(mgr: JobManager, model_id: str) -> Dict[str, Any]:
    for entry in _list_servable_checkpoints(mgr):
        if entry["id"] == model_id:
            return entry
    raise HTTPException(
        status_code=404,
        detail=f"Model '{model_id}' not found among completed verified runs. Query GET /v1/models to list available models.",
    )


def _estimate_prompt_tokens(messages: List[Dict[str, str]]) -> int:
    return sum(max(1, len(m.get("content", "").split())) for m in messages)


@router.get("/api/v1/serving/keys")
def list_serving_api_keys():
    """Lists metadata for local OpenAI-compatible serving API keys (never returns raw secrets or hashes)."""
    mgr = JobManager()
    return {"keys": _key_store(mgr).list_keys()}


@router.post("/api/v1/serving/keys", status_code=201)
def create_serving_api_key(req: ApiKeyCreateRequest):
    """Creates a hashed local `sk-pq-...` API key and returns the plaintext token once."""
    mgr = JobManager()
    record, raw_token = _key_store(mgr).create_key(req.name)
    return {
        "key": record,
        "api_key": raw_token,
        "notice": "Save this API key now — it will not be shown again.",
    }


@router.post("/api/v1/serving/keys/{key_id}/rotate")
def rotate_serving_api_key(key_id: str):
    """Revokes an existing key and issues a replacement token shown once."""
    mgr = JobManager()
    result = _key_store(mgr).rotate_key(key_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found.")
    record, raw_token = result
    return {
        "key": record,
        "api_key": raw_token,
        "notice": "Previous key revoked. Save the new API key now — it will not be shown again.",
    }


@router.delete("/api/v1/serving/keys/{key_id}")
def revoke_serving_api_key(key_id: str):
    """Revokes a local serving API key immediately."""
    mgr = JobManager()
    record = _key_store(mgr).revoke_key(key_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found.")
    return {"key": record, "revoked": True}


@router.get("/v1/models")
def openai_list_models(request: Request):
    """OpenAI-compatible model listing of verified completed pruned checkpoints."""
    mgr = JobManager()
    _require_api_key(request, mgr)
    data = [
        {
            "id": item["id"],
            "object": "model",
            "created": item["created"],
            "owned_by": item["owned_by"],
            "metadata": item["metadata"],
        }
        for item in _list_servable_checkpoints(mgr)
    ]
    return {"object": "list", "data": data}


@router.post("/v1/chat/completions")
async def openai_chat_completions(req: OpenAIChatCompletionRequest, request: Request):
    """OpenAI-compatible Chat Completions endpoint backed by the single-slot ModelSessionManager."""
    mgr = JobManager()
    _require_api_key(request, mgr)
    _ensure_no_active_job(mgr, None)

    if not _DEVICE_RE.match(req.device.strip().lower()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{req.device}'. Use auto, cpu, mps, or cuda[:index].",
        )
    if not req.messages or not any(m.content.strip() for m in req.messages):
        raise HTTPException(status_code=400, detail="At least one non-empty message is required.")

    entry = _resolve_servable_model(mgr, req.model)
    model_ref = entry["checkpoint_path"]
    messages_payload = [{"role": m.role, "content": m.content} for m in req.messages]
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
    created_ts = int(time.time())
    session_mgr = ModelSessionManager()

    try:
        stream_id, cancel_event = session_mgr.begin_stream(stream_id=completion_id)
    except SessionBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if req.stream:
        async def sse_generator():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

            def _push(frame: str) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, frame)

            def _worker() -> None:
                try:
                    target_device = _resolve_device(req.device)
                    loaded_slot, _ = session_mgr.ensure_loaded(
                        model_ref=model_ref,
                        device=target_device,
                        loader=routes_chat._load_model_for_session,
                    )
                    rendered_prompt, _ = render_chat_messages(
                        loaded_slot.tokenizer,
                        messages_payload,
                        system_prompt=req.system_prompt,
                        use_chat_template=True,
                    )
                    role_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    _push(f"data: {json.dumps(role_chunk)}\n\n")
                    for chunk in routes_chat._stream_tokens_from_model(
                        model=loaded_slot.model,
                        tokenizer=loaded_slot.tokenizer,
                        device=target_device,
                        rendered_prompt=rendered_prompt,
                        max_new_tokens=req.max_tokens,
                        temperature=req.temperature,
                        cancel_event=cancel_event,
                    ):
                        if cancel_event.is_set():
                            break
                        safe_chunk = str(sanitize_sensitive_data(chunk))
                        frame_obj = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {"content": safe_chunk}, "finish_reason": None}],
                        }
                        _push(f"data: {json.dumps(frame_obj)}\n\n")
                    stop_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    _push(f"data: {json.dumps(stop_chunk)}\n\n")
                    _push("data: [DONE]\n\n")
                except Exception as exc:
                    err_obj = {
                        "error": {
                            "message": str(sanitize_sensitive_data(str(exc))),
                            "type": "server_error",
                        }
                    }
                    _push(f"data: {json.dumps(err_obj)}\n\n")
                    _push("data: [DONE]\n\n")
                finally:
                    session_mgr.end_stream(stream_id)
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            worker = threading.Thread(target=_worker, daemon=True, name=f"OpenAIStream-{completion_id}")
            worker.start()
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        frame = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
                        continue
                    if frame is None:
                        break
                    yield frame
            finally:
                cancel_event.set()
                worker.join(timeout=5.0)
                session_mgr.end_stream(stream_id)

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming completion
    def _run_sync() -> Dict[str, Any]:
        target_device = _resolve_device(req.device)
        loaded_slot, _ = session_mgr.ensure_loaded(
            model_ref=model_ref,
            device=target_device,
            loader=routes_chat._load_model_for_session,
        )
        rendered_prompt, _ = render_chat_messages(
            loaded_slot.tokenizer,
            messages_payload,
            system_prompt=req.system_prompt,
            use_chat_template=True,
        )
        parts: List[str] = []
        completion_tokens = 0
        for chunk in routes_chat._stream_tokens_from_model(
            model=loaded_slot.model,
            tokenizer=loaded_slot.tokenizer,
            device=target_device,
            rendered_prompt=rendered_prompt,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            cancel_event=cancel_event,
        ):
            parts.append(str(sanitize_sensitive_data(chunk)))
            completion_tokens += 1
        prompt_tokens = _estimate_prompt_tokens(messages_payload)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(parts)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    try:
        return await asyncio.to_thread(_run_sync)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(sanitize_sensitive_data(str(exc))),
        ) from exc
    finally:
        session_mgr.end_stream(stream_id)
