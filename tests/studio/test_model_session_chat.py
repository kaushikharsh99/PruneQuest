"""Offline unit and API tests for persistent model session, SSE chat streaming,
chat-template rendering, and Model Battle preference voting (#234)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from prunequest.studio.api import routes_chat
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager
from prunequest.studio.workers.model_session import (
    ModelSessionManager,
    SessionBusyError,
    render_chat_messages,
)


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.split("\n\n"):
        event_name = "message"
        data_lines: list[str] = []
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class _FakeTokenizer:
    def __init__(self, chat_template: str | None = None):
        self.chat_template = chat_template
        self.last_call: dict | None = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_call = {"messages": messages, "kwargs": kwargs}
        prefix = f"[{kwargs['chat_template']}] " if kwargs.get("chat_template") else "[TPL] "
        return prefix + " | ".join(f"{m['role']}:{m['content']}" for m in messages)


@pytest.fixture()
def chat_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "run-chat-1"
    ckpt = run_dir / "best"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "run-chat-1",
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "checkpoint_directory": str(ckpt),
                "results": {"original_parameters": 500_000_000, "baseline_accuracy": 0.5},
            }
        ),
        encoding="utf-8",
    )
    mgr = JobManager()
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    monkeypatch.setattr(mgr, "list_jobs", lambda: [])
    monkeypatch.setattr(mgr, "get_job", lambda _rid: None)

    session_mgr = ModelSessionManager()
    session_mgr.reset()
    yield TestClient(create_app()), run_dir, session_mgr, mgr
    session_mgr.reset()


def test_model_session_manager_cache_eviction_and_busy_guards():
    mgr = ModelSessionManager()
    mgr.reset()
    loads: list[tuple[str, str]] = []

    def fake_loader(model_ref: str, device: str):
        loads.append((model_ref, device))
        return object(), _FakeTokenizer(chat_template="built-in"), "float32"

    try:
        slot1, hit1 = mgr.ensure_loaded("model-a", "cpu", ttl_sec=60, loader=fake_loader)
        assert hit1 is False
        assert slot1.has_chat_template is True

        slot2, hit2 = mgr.ensure_loaded("model-a", "cpu", ttl_sec=60, loader=fake_loader)
        assert hit2 is True
        assert slot2 is slot1
        assert loads == [("model-a", "cpu")]

        # Switching models evicts the previous single slot.
        _, hit3 = mgr.ensure_loaded("model-b", "cpu", ttl_sec=60, loader=fake_loader)
        assert hit3 is False
        assert mgr.get_status()["model_ref"] == "model-b"

        # Active stream blocks unload and concurrent streams.
        sid, cancel_ev = mgr.begin_stream("stream-1")
        with pytest.raises(SessionBusyError):
            mgr.begin_stream("stream-2")
        with pytest.raises(SessionBusyError):
            mgr.unload()
        assert mgr.cancel_active("stream-1") is True
        assert cancel_ev.is_set() is True
        mgr.end_stream(sid)

        # TTL expiration evicts lazily when idle.
        mgr._slot.last_used_at -= 120
        assert mgr.get_status()["loaded"] is False
    finally:
        mgr.reset()


def test_render_chat_messages_template_and_fallback():
    tok_with_tpl = _FakeTokenizer(chat_template="default")
    rendered, used = render_chat_messages(
        tok_with_tpl,
        [{"role": "user", "content": "Hi"}],
        system_prompt="Be brief.",
        use_chat_template=True,
    )
    assert used is True
    assert rendered == "[TPL] system:Be brief. | user:Hi"

    rendered_custom, used_custom = render_chat_messages(
        _FakeTokenizer(chat_template=None),
        [{"role": "user", "content": "Hello"}],
        use_chat_template=True,
        chat_template="CUSTOM",
    )
    assert used_custom is True
    assert rendered_custom == "[CUSTOM] user:Hello"

    plain_single, used_single = render_chat_messages(
        _FakeTokenizer(chat_template=None),
        [{"role": "user", "content": "Exact prompt"}],
        use_chat_template=True,
    )
    assert used_single is False
    assert plain_single == "Exact prompt"

    plain_multi, used_multi = render_chat_messages(
        _FakeTokenizer(chat_template="default"),
        [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}, {"role": "user", "content": "Q2"}],
        use_chat_template=False,
    )
    assert used_multi is False
    assert plain_multi == "User: Q1\nAssistant: A1\nUser: Q2\nAssistant:"


def test_stream_chat_reuses_warm_session_and_supports_unload(chat_client, monkeypatch: pytest.MonkeyPatch):
    client, _, session_mgr, _ = chat_client
    load_calls: list[str] = []

    def fake_loader(model_ref: str, device: str):
        load_calls.append(model_ref)
        return object(), _FakeTokenizer(chat_template="built-in"), "float32"

    def fake_stream(model, tokenizer, device, rendered_prompt, max_new_tokens, temperature, cancel_event):
        for chunk in ("Structured ", "pruning ", "works."):
            if cancel_event.is_set():
                break
            yield chunk

    monkeypatch.setattr(routes_chat, "_load_model_for_session", fake_loader)
    monkeypatch.setattr(routes_chat, "_stream_tokens_from_model", fake_stream)
    monkeypatch.setattr(routes_chat, "_resolve_device", lambda _d: "cpu")

    presets_res = client.get("/api/v1/runs/run-chat-1/chat/presets")
    assert presets_res.status_code == 200
    assert len(presets_res.json()["presets"]) >= 3

    payload = {
        "messages": [{"role": "user", "content": "Explain pruning."}],
        "mode": "pruned",
        "device": "cpu",
        "max_new_tokens": 32,
    }
    first = client.post("/api/v1/runs/run-chat-1/chat/stream", json=payload)
    assert first.status_code == 200
    events1 = _parse_sse_events(first.text)
    tokens1 = [p["text"] for name, p in events1 if name == "token"]
    assert "".join(tokens1) == "Structured pruning works."
    slot_done1 = [p for name, p in events1 if name == "slot_done"][0]
    assert slot_done1["cache_hit"] is False
    assert slot_done1["template_used"] is True
    assert slot_done1["tokens_generated"] == 3

    second = client.post("/api/v1/runs/run-chat-1/chat/stream", json=payload)
    assert second.status_code == 200
    events2 = _parse_sse_events(second.text)
    slot_done2 = [p for name, p in events2 if name == "slot_done"][0]
    assert slot_done2["cache_hit"] is True
    assert len(load_calls) == 1

    status = client.get("/api/v1/models/session").json()
    assert status["loaded"] is True
    assert status["has_chat_template"] is True

    unload = client.post("/api/v1/models/session/unload")
    assert unload.status_code == 200
    assert unload.json()["unloaded"] is True
    assert session_mgr.get_status()["loaded"] is False


def test_stream_battle_sanitizes_errors_and_persists_votes(chat_client, monkeypatch: pytest.MonkeyPatch):
    client, run_dir, _, _ = chat_client

    def fake_loader(model_ref: str, device: str):
        if model_ref == "Qwen/Qwen2.5-0.5B-Instruct":
            raise RuntimeError("offline with token hf_secret1234567890abcd")
        return object(), _FakeTokenizer(chat_template=None), "float32"

    def fake_stream(model, tokenizer, device, rendered_prompt, max_new_tokens, temperature, cancel_event):
        yield "Pruned answer"

    monkeypatch.setattr(routes_chat, "_load_model_for_session", fake_loader)
    monkeypatch.setattr(routes_chat, "_stream_tokens_from_model", fake_stream)
    monkeypatch.setattr(routes_chat, "_resolve_device", lambda _d: "cpu")

    res = client.post(
        "/api/v1/runs/run-chat-1/chat/stream",
        json={"messages": [{"role": "user", "content": "Hello"}], "mode": "battle", "device": "cpu"},
    )
    assert res.status_code == 200
    events = _parse_sse_events(res.text)
    done_by_slot = {p["slot"]: p for name, p in events if name == "slot_done"}
    assert done_by_slot["pruned"]["output_text"] == "Pruned answer"
    assert done_by_slot["baseline"]["error"] is not None
    assert "hf_secret" not in done_by_slot["baseline"]["error"]
    assert "[REDACTED]" in done_by_slot["baseline"]["error"]

    # Record and tally Model Battle preference votes.
    v1 = client.post(
        "/api/v1/runs/run-chat-1/chat/votes",
        json={"prompt": "Hello", "winner": "pruned", "pruned_tokens": 2, "baseline_tokens": 0},
    )
    assert v1.status_code == 200
    assert v1.json()["tally"] == {"pruned": 1, "baseline": 0, "tie": 0, "both_bad": 0, "total": 1}

    v2 = client.post(
        "/api/v1/runs/run-chat-1/chat/votes",
        json={"prompt": "World", "winner": "tie"},
    )
    assert v2.status_code == 200
    votes_get = client.get("/api/v1/runs/run-chat-1/chat/votes")
    assert votes_get.status_code == 200
    assert votes_get.json()["tally"]["total"] == 2
    assert (run_dir / "prompt_battle_votes.jsonl").is_file()


def test_stream_chat_blocks_when_job_or_session_busy(chat_client, monkeypatch: pytest.MonkeyPatch):
    client, _, session_mgr, mgr = chat_client
    busy_job = SimpleNamespace(run_id="active-opt-1", status="running")
    monkeypatch.setattr(mgr, "get_active_job", lambda: busy_job)

    res_job = client.post(
        "/api/v1/runs/run-chat-1/chat/stream",
        json={"messages": [{"role": "user", "content": "Hi"}]},
    )
    assert res_job.status_code == 409

    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    sid, _ = session_mgr.begin_stream("stream-busy")
    try:
        res_busy = client.post(
            "/api/v1/runs/run-chat-1/chat/stream",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )
        assert res_busy.status_code == 409
    finally:
        session_mgr.end_stream(sid)
