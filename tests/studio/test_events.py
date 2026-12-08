"""
Tests for Studio SSE event streaming and replay.
"""

import asyncio
import threading
from unittest.mock import patch
from fastapi.testclient import TestClient
from prunequest.orchestrator.optimizer import OptimizationResult
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager, StudioJob
from prunequest.events.models import OptimizationEvent, EventCategory, EventPhase


def _event(run_id, sequence):
    return OptimizationEvent.create(
        run_id=run_id,
        sequence=sequence,
        event_type=EventCategory.RUN_STARTED,
        phase=EventPhase.PREFLIGHT,
        payload={"sequence": sequence},
    )


def test_worker_thread_delivers_events_to_the_owning_loop_in_debug_mode():
    async def stream_events():
        job = StudioJob("job_test", "run_test", "running", {})
        queue = asyncio.Queue()
        job.add_listener(queue)
        events = [_event(job.run_id, sequence) for sequence in (1, 2)]
        waiters = [asyncio.create_task(queue.get()) for _ in events]
        await asyncio.sleep(0)

        worker = threading.Thread(target=lambda: [job.add_event(event) for event in events])
        worker.start()
        worker.join(timeout=2)
        assert not worker.is_alive()

        received = await asyncio.wait_for(asyncio.gather(*waiters), timeout=2)
        assert received == events
        job.remove_listener(queue)

    asyncio.run(stream_events(), debug=True)


def test_removed_listener_is_not_notified_after_its_loop_closes():
    job = StudioJob("job_test", "run_test", "running", {})

    async def add_and_remove_listener():
        queue = asyncio.Queue()
        job.add_listener(queue)
        job.remove_listener(queue)
        return queue

    queue = asyncio.run(add_and_remove_listener(), debug=True)
    worker = threading.Thread(target=job.add_event, args=(_event(job.run_id, 1),))
    worker.start()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert queue.empty()


def test_sse_event_streaming_and_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    app = create_app()
    client = TestClient(app)

    mgr = JobManager(runs_root=str(tmp_path))

    with patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize") as mock_opt:
        mock_opt.return_value = OptimizationResult(
            status="completed",
            best_checkpoint=None,
            original_params=1000,
            final_params=800,
            params_pruned=200,
            compression_ratio=1.25,
            baseline_accuracy=0.8,
            final_accuracy=0.8,
            accuracy_retention=1.0,
            strategy_used="joint",
            iterations_completed=1,
            run_dir="runs/test_stream",
        )
        job = mgr.start_job({"model_id": "test/stream_model", "output_dir": str(tmp_path / "test_stream")})

        # Add mock events to job
        ev1 = OptimizationEvent.create(
            run_id=job.run_id,
            sequence=1,
            event_type=EventCategory.RUN_STARTED,
            phase=EventPhase.PREFLIGHT,
            payload={"model_id": "test/stream_model"},
        )
        ev2 = OptimizationEvent.create(
            run_id=job.run_id,
            sequence=2,
            event_type=EventCategory.BASELINE_COMPLETED,
            phase=EventPhase.BASELINE,
            payload={"accuracy": 0.85},
        )
        job.add_event(ev1)
        job.add_event(ev2)
        job.status = "completed"

        # Request SSE stream
        res = client.get(f"/api/v1/runs/{job.run_id}/events")
        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]
        text = res.text
        assert "run_started" in text or "RUN_STARTED" in text
        assert "baseline_completed" in text or "BASELINE_COMPLETED" in text

        # Test replay starting from event ID 1 (should only return event 2)
        res_replay = client.get(f"/api/v1/runs/{job.run_id}/events?last_event_id=1")
        assert res_replay.status_code == 200
        text_replay = res_replay.text
        assert "baseline_completed" in text_replay or "BASELINE_COMPLETED" in text_replay


def test_sse_stream_returns_404_for_unknown_run(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    JobManager(runs_root=str(tmp_path))
    with TestClient(create_app()) as client:
        res = client.get("/api/v1/runs/does-not-exist/events")
        assert res.status_code == 404
