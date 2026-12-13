"""Tests for Batch A: #68 (reuse inspection), #69 (cancellation finalization), #70 (preserve best), #71 (SSE replay gap), #73 (finalization failure recovery)."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from prunequest.events import EventCategory, EventPhase, OptimizationEvent
from prunequest.orchestrator.optimizer import UnifiedOptimizer
from prunequest.orchestrator.strategy import PruningStrategy
from prunequest.runs import RunLock


def _mock_preflight_plan(output_dir: str):
    return SimpleNamespace(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        model_type="qwen2",
        architecture_class="decoder_only_dense",
        layers=24,
        hidden_size=896,
        intermediate_size=4864,
        benchmark="gsm8k",
        strategy=PruningStrategy.BLOCK,
        strategy_reason="test",
        preset=SimpleNamespace(name="quick", value="quick", calibration_samples=8, screening_samples=4, acceptance_samples=8),
        retention=0.99,
        device="cpu",
        device_name="CPU",
        free_vram_gb=16.0,
        parameter_count=500_000_000,
        weights_gb=1.0,
        working_memory_gb=2.0,
        disk_needed_gb=2.0,
        free_disk_gb=50.0,
        output_dir=output_dir,
        calibration_samples=8,
        screening_samples=4,
        acceptance_samples=8,
        max_iterations=2,
        batch_size=1,
        dataset=None,
        dataset_format=None,
        dataset_task_type=None,
        dataset_scorer=None,
        warnings=[],
        disk_sufficient=True,
        inspection_report=None,
    )


def test_issue_68_reuses_inspection_across_preflight_and_config(tmp_path):
    run_dir = tmp_path / "run_68"
    with patch("prunequest.orchestrator.strategy.StrategyResolver.resolve") as mock_resolve:
        mock_resolve.return_value = (PruningStrategy.BLOCK, "ok", MagicMock(descriptor=SimpleNamespace(
            model_type="qwen2",
            architecture_class=SimpleNamespace(value="decoder_only_dense"),
            num_hidden_layers=24,
            hidden_size=896,
            intermediate_size=4864,
            raw_config={"intermediate_size": 4864, "vocab_size": 151936, "num_hidden_layers": 24, "hidden_size": 896},
        )))
        with patch("prunequest.orchestrator.optimizer.UnifiedOptimizer.optimize") as _:
            pass

        from prunequest.orchestrator.config_builder import AutoConfigBuilder
        from prunequest.orchestrator.preflight import PreflightChecker

        plan = PreflightChecker.plan("Qwen/Qwen2.5-0.5B-Instruct", output_dir=str(run_dir), device="cpu")
        assert mock_resolve.call_count == 1
        AutoConfigBuilder.build(
            "Qwen/Qwen2.5-0.5B-Instruct",
            output_dir=str(run_dir),
            device="cpu",
            resolved_strategy=plan.strategy,
        )
        assert mock_resolve.call_count == 1


def test_issue_69_cancellation_finalizes_interrupted_run_and_releases_lock(tmp_path):
    run_dir = tmp_path / "run_69"
    plan = _mock_preflight_plan(str(run_dir))
    mock_cfg = MagicMock()
    mock_cfg.to_yaml = MagicMock()

    with patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=plan), \
         patch("prunequest.orchestrator.optimizer.AutoConfigBuilder.build", return_value=(mock_cfg, PruningStrategy.BLOCK, plan.preset, "cpu", str(run_dir))), \
         patch("prunequest.core.controller.SearchController", side_effect=KeyboardInterrupt("cancelled")):
        res = UnifiedOptimizer.optimize(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            output=str(run_dir),
            device="cpu",
            no_progress=True,
            cancel_check=lambda: True,
        )

    assert res.status == "interrupted"
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "interrupted"
    assert manifest["resumable"] is True
    # Lock must be released so acquiring again succeeds immediately
    lock = RunLock(str(run_dir))
    lock.acquire()
    lock.release()


def test_issue_70_preserves_previous_best_on_failed_promotion(tmp_path):
    run_dir = tmp_path / "run_70"
    best_dir = run_dir / "best"
    best_dir.mkdir(parents=True)
    (best_dir / "weights.bin").write_text("previous_valid_best", encoding="utf-8")

    cand_dir = run_dir / "checkpoints" / "cand_2"
    cand_dir.mkdir(parents=True)
    (cand_dir / "weights.bin").write_text("corrupted_new", encoding="utf-8")

    plan = _mock_preflight_plan(str(run_dir))
    mock_cfg = MagicMock()
    mock_cfg.to_yaml = MagicMock()

    mock_ctrl = MagicMock()
    mock_ctrl.baseline_accuracy = 0.8
    mock_ctrl.baseline_params = 100
    mock_ctrl.run.return_value = {
        "best_checkpoint": str(cand_dir),
        "original_params": 100,
        "final_params": 80,
        "baseline_accuracy": 0.8,
        "final_accuracy": 0.79,
        "status": "completed",
    }

    with patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=plan), \
         patch("prunequest.orchestrator.optimizer.AutoConfigBuilder.build", return_value=(mock_cfg, PruningStrategy.BLOCK, plan.preset, "cpu", str(run_dir))), \
         patch("prunequest.core.controller.SearchController", return_value=mock_ctrl), \
         patch("prunequest.orchestrator.optimizer.CheckpointValidator.validate", return_value=(False, "corrupted")):
        res = UnifiedOptimizer.optimize(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            output=str(run_dir),
            device="cpu",
            no_progress=True,
        )

    assert (best_dir / "weights.bin").read_text(encoding="utf-8") == "previous_valid_best"
    assert res.best_checkpoint == str(best_dir)


def test_issue_73_report_failure_still_writes_manifest_and_releases_lock(tmp_path):
    run_dir = tmp_path / "run_73"
    plan = _mock_preflight_plan(str(run_dir))
    mock_cfg = MagicMock()
    mock_cfg.to_yaml = MagicMock()

    mock_ctrl = MagicMock()
    mock_ctrl.baseline_accuracy = 0.8
    mock_ctrl.baseline_params = 100
    mock_ctrl.run.return_value = {
        "best_checkpoint": None,
        "original_params": 100,
        "final_params": 100,
        "baseline_accuracy": 0.8,
        "final_accuracy": 0.8,
        "status": "completed",
    }

    with patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=plan), \
         patch("prunequest.orchestrator.optimizer.AutoConfigBuilder.build", return_value=(mock_cfg, PruningStrategy.BLOCK, plan.preset, "cpu", str(run_dir))), \
         patch("prunequest.core.controller.SearchController", return_value=mock_ctrl), \
         patch("prunequest.orchestrator.optimizer.UnifiedReportGenerator.generate_all_reports", side_effect=RuntimeError("disk full")):
        res = UnifiedOptimizer.optimize(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            output=str(run_dir),
            device="cpu",
            no_progress=True,
        )

    assert res.status == "completed"
    results_json = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert "disk full" in results_json["report_error"]
    assert json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["status"] == "completed"
    lock = RunLock(str(run_dir))
    lock.acquire()
    lock.release()


def test_issue_71_sse_stream_no_gap_or_duplicate_between_replay_and_live():
    from starlette.requests import Request
    from prunequest.studio.api.routes_runs import stream_events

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
            # Simulate event arriving during/right after replay snapshot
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
