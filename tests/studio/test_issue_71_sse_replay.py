"""Test for Issue #71: SSE stream replay/live handoff has no gap or duplicate."""

import asyncio
from unittest.mock import patch

from starlette.requests import Request

from prunequest.events import EventCategory, EventPhase, OptimizationEvent
from prunequest.studio.api.routes_runs import stream_events


def test_issue_71_sse_stream_no_gap_or_duplicate_between_replay_and_live():
    ev1 = OptimizationEvent.create("r1", 1, EventCategory.RUN_STARTED, EventPhase.PREFLIGHT)
    ev2 = OptimizationEvent.create("r1", 2, EventCategory.CANDIDATE_PROPOSED, EventPhase.SCREENING)

    class FakeJob:
        run_id = "r1"
        status = "running"
        recovered = False
        events = [ev1]

        def __init__(self):
            import threading
            self._lock = threading.Lock()
            self.listeners = []

        def add_listener(self, q):
            self.listeners.append(q)
            q.put_nowait(ev1)  # duplicate of replayed
            q.put_nowait(ev2)  # live event
            self.status = "completed"

        def remove_listener(self, q):
            if q in self.listeners:
                self.listeners.remove(q)

    job = FakeJob()

    async def _collect():
        scope = {"type": "http", "headers": []}

        async def _receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        req = Request(scope, receive=_receive)
        with patch("prunequest.studio.api.routes_runs._resolve_run", return_value=(None, job)):
            resp = await stream_events("r1", req, last_event_id=0)
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
            return "".join(chunks)

    body = asyncio.run(_collect())
    assert body.count('"sequence": 1') == 1
    assert body.count('"sequence": 2') == 1
