"""
Unit tests for the PruneQuest UX Release A Orchestrator.
Tests strategy auto-resolution, presets, hardware inspection, preflight planning,
zero-YAML configuration building, standardized artifacts, and the high-level Python API.
"""

import os
import json
import tempfile
import pytest
from unittest.mock import patch, MagicMock

from prunequest.orchestrator.presets import (
    OptimizationPreset,
    PresetConfig,
    get_preset_config,
)
from prunequest.orchestrator.hardware import HardwareInspector
from prunequest.orchestrator.strategy import StrategyResolver, PruningStrategy
from prunequest.orchestrator.config_builder import AutoConfigBuilder
from prunequest.orchestrator.preflight import PreflightChecker, PreflightPlan
from prunequest.orchestrator.optimizer import UnifiedOptimizer, OptimizationResult
from prunequest import optimize
from prunequest.sweep.config import JointSweepConfig
from prunequest.flap.config import FLAPConfig
from prunequest.config import PruneQuestConfig


def test_presets():
    quick = get_preset_config(OptimizationPreset.QUICK)
    assert isinstance(quick, PresetConfig)
    assert quick.calibration_samples == 32
    assert quick.screening_samples == 16
    assert quick.acceptance_samples == 64

    balanced = get_preset_config("balanced")
    assert balanced.calibration_samples == 128
    assert balanced.screening_samples == 64
    assert balanced.acceptance_samples == 256

    thorough = get_preset_config(OptimizationPreset.THOROUGH)
    assert thorough.calibration_samples == 256
    assert thorough.screening_samples == 128
    assert thorough.acceptance_samples == 512

    with pytest.raises(ValueError):
        get_preset_config("ultra_hyper_mode")


def test_hardware_inspector():
    sys_info = HardwareInspector.inspect()
    assert hasattr(sys_info, "system_ram_gb")
    assert hasattr(sys_info, "free_disk_gb")
    assert hasattr(sys_info, "cuda_available")

    resolved_cpu = HardwareInspector.resolve_device("cpu")
    assert resolved_cpu == "cpu"

    resolved_auto = HardwareInspector.resolve_device("auto")
    assert resolved_auto.startswith("cuda:") or resolved_auto in ("cpu", "mps")

    mem_est = HardwareInspector.estimate_memory_needs(500_000_000)
    assert mem_est["weights_gb"] > 0.5
    assert mem_est["working_memory_gb"] > mem_est["weights_gb"]
    assert mem_est["disk_needed_gb"] > 0.0


def test_hardware_inspector_uses_selected_cuda_device(tmp_path):
    gigabyte = 1024**3
    with (
        patch("prunequest.orchestrator.hardware.torch.cuda.is_available", return_value=True),
        patch("prunequest.orchestrator.hardware.torch.cuda.device_count", return_value=2),
        patch(
            "prunequest.orchestrator.hardware.torch.cuda.get_device_name",
            side_effect=lambda index: f"GPU {index}",
        ) as get_device_name,
        patch(
            "prunequest.orchestrator.hardware.torch.cuda.mem_get_info",
            side_effect=lambda index: ((index + 1) * gigabyte, (index + 2) * gigabyte),
        ) as get_memory_info,
    ):
        report = HardwareInspector.inspect(str(tmp_path), device="cuda:1")
        resolved = HardwareInspector.resolve_device("cuda:1")

    assert resolved == "cuda:1"
    assert report.device_name == "GPU 1"
    assert report.free_vram_gb == 2.0
    assert report.total_vram_gb == 3.0
    get_device_name.assert_called_once_with(1)
    get_memory_info.assert_called_once_with(1)


def test_resolve_device_rejects_unavailable_cuda_index():
    with (
        patch("prunequest.orchestrator.hardware.torch.cuda.is_available", return_value=True),
        patch("prunequest.orchestrator.hardware.torch.cuda.device_count", return_value=1),
        pytest.raises(ValueError, match="only 1 CUDA device"),
    ):
        HardwareInspector.resolve_device("cuda:1")


def test_hardware_inspection_for_cpu_does_not_query_cuda(tmp_path):
    with (
        patch("prunequest.orchestrator.hardware.torch.cuda.is_available", return_value=True),
        patch("prunequest.orchestrator.hardware.torch.cuda.get_device_name") as get_device_name,
        patch("prunequest.orchestrator.hardware.torch.cuda.mem_get_info") as get_memory_info,
    ):
        report = HardwareInspector.inspect(str(tmp_path), device="cpu")

    assert report.device_name == "CPU"
    assert report.free_vram_gb == 0.0
    assert report.recommended_device == "cpu"
    get_device_name.assert_not_called()
    get_memory_info.assert_not_called()


def test_resolve_device_returns_normalized_cuda_identifier():
    """resolve_device must return the canonical string, not the raw user input."""
    with (
        patch("prunequest.orchestrator.hardware.torch.cuda.is_available", return_value=True),
        patch("prunequest.orchestrator.hardware.torch.cuda.device_count", return_value=2),
    ):
        assert HardwareInspector.resolve_device("  CUDA:1  ") == "cuda:1"
        assert HardwareInspector.resolve_device("cuda:1") == "cuda:1"
        assert HardwareInspector.resolve_device("  CPU ") == "cpu"


def test_preflight_vram_warning_for_non_normalized_cuda_device():
    """A raw 'CUDA:1' request must still trigger the VRAM warning path in plan()."""
    descriptor = MagicMock()
    descriptor.model_type = "qwen2"
    descriptor.architecture_class.value = "decoder"
    descriptor.num_hidden_layers = 4
    descriptor.hidden_size = 512
    descriptor.raw_config = {
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "vocab_size": 32000,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
    }
    report = MagicMock(descriptor=descriptor)
    hw = MagicMock(free_vram_gb=0.0, free_disk_gb=500.0, device_name="GPU 1")

    with patch(
        "prunequest.orchestrator.preflight.StrategyResolver.resolve",
        return_value=(PruningStrategy.JOINT, "test", report),
    ), patch(
        "prunequest.orchestrator.preflight.HardwareInspector.inspect", return_value=hw
    ) as inspect_hardware, patch(
        "prunequest.orchestrator.hardware.torch.cuda.is_available", return_value=True
    ), patch(
        "prunequest.orchestrator.hardware.torch.cuda.device_count", return_value=2
    ):
        plan = PreflightChecker.plan(
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            device=" CUDA:1 ",
            output_dir="runs/test_run",
        )

    assert plan.device == "cuda:1"
    assert plan.device_name == "GPU 1"
    assert any("GPU VRAM" in warning for warning in plan.warnings)
    # The device passed to hardware inspection must already be canonical.
    assert inspect_hardware.call_args.kwargs["device"] == "cuda:1"


def test_inspect_checks_cuda_availability_before_device_count(tmp_path):
    """When CUDA is unavailable the availability error must win and device_count is not queried."""
    with (
        patch("prunequest.orchestrator.hardware.torch.cuda.is_available", return_value=False),
        patch("prunequest.orchestrator.hardware.torch.cuda.device_count") as device_count,
        pytest.raises(ValueError, match="CUDA is not available"),
    ):
        HardwareInspector.inspect(str(tmp_path), device="cuda:0")

    device_count.assert_not_called()


def test_strategy_resolver():
    # Test Auto resolution for Qwen2 (decoder with SwiGLU support -> JOINT)
    strat, reason, insp = StrategyResolver.resolve("Qwen/Qwen2.5-0.5B-Instruct", PruningStrategy.AUTO)
    assert strat == PruningStrategy.JOINT
    assert "qwen2" in insp.descriptor.model_type.lower()

    # Test explicit strategy override
    strat_block, _, _ = StrategyResolver.resolve("Qwen/Qwen2.5-0.5B-Instruct", PruningStrategy.BLOCK)
    assert strat_block == PruningStrategy.BLOCK

    strat_flap, _, _ = StrategyResolver.resolve("Qwen/Qwen2.5-0.5B-Instruct", PruningStrategy.FLAP)
    assert strat_flap == PruningStrategy.FLAP

    # Test rejection of quantized / MoE models
    with pytest.raises(ValueError) as exc:
        StrategyResolver.resolve("mistralai/Mixtral-8x7B-v0.1", PruningStrategy.AUTO)
    assert "Mixture-of-Experts" in str(exc.value)

    with pytest.raises(ValueError) as exc_awq:
        StrategyResolver.resolve("TheBloke/Llama-2-7B-AWQ", PruningStrategy.AUTO)
    assert "quantized" in str(exc_awq.value).lower()


def test_auto_config_builder():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Build Joint config (zero-YAML)
        joint_cfg, strat, preset_cfg, dev, out_dir = AutoConfigBuilder.build(
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            benchmark="gsm8k",
            retain=0.98,
            preset="quick",
            strategy="joint",
            device="cpu",
            output_dir=tmpdir,
        )
        assert isinstance(joint_cfg, JointSweepConfig)
        assert strat == PruningStrategy.JOINT
        assert joint_cfg.pruning.retention == 0.98
        assert joint_cfg.calibration.num_samples == 32
        assert joint_cfg.model.device == "cpu"

        # Build FLAP config (zero-YAML)
        flap_cfg, strat_f, _, _, _ = AutoConfigBuilder.build(
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            benchmark="gsm8k",
            retain=0.95,
            preset="balanced",
            strategy="flap",
            device="cpu",
            output_dir=tmpdir,
        )
        assert isinstance(flap_cfg, FLAPConfig)
        assert strat_f == PruningStrategy.FLAP
        assert flap_cfg.pruning.retention == 0.95
        assert flap_cfg.calibration.num_samples == 128

        # Build Block config (zero-YAML)
        block_cfg, strat_b, _, _, _ = AutoConfigBuilder.build(
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            benchmark="gsm8k",
            retain=0.99,
            preset="thorough",
            strategy="block",
            device="cpu",
            output_dir=tmpdir,
        )
        assert isinstance(block_cfg, PruneQuestConfig)
        assert strat_b == PruningStrategy.BLOCK
        assert block_cfg.pruning.retain == 0.99
        assert block_cfg.benchmark.sample_limit == 512


def test_preflight_checker():
    plan = PreflightChecker.plan(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        benchmark="gsm8k",
        retain=0.99,
        preset="balanced",
        strategy="auto",
        device="cpu",
        output_dir="runs/test_run",
    )
    assert isinstance(plan, PreflightPlan)
    assert plan.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert plan.strategy == PruningStrategy.JOINT
    assert plan.preset == OptimizationPreset.BALANCED
    assert plan.parameter_count > 0
    assert plan.weights_gb == HardwareInspector.estimate_memory_needs(plan.parameter_count)["weights_gb"]

    # Rendering plan does not raise exception
    PreflightChecker.render_plan(plan)


def test_preflight_preserves_dataset_and_hardware_warnings():
    """Dataset validation warnings must survive alongside hardware warnings."""
    descriptor = MagicMock()
    descriptor.model_type = "qwen2"
    descriptor.architecture_class.value = "decoder"
    # Large enough that the estimated disk need doesn't round to 0 GB.
    descriptor.num_hidden_layers = 32
    descriptor.hidden_size = 4096
    descriptor.raw_config = {
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "vocab_size": 32000,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    }
    report = MagicMock(descriptor=descriptor)

    # Low free disk space triggers the hardware disk warning.
    hw = MagicMock(free_vram_gb=0.0, free_disk_gb=0.0, device_name="CPU")
    ds_report = MagicMock(
        format="jsonl",
        task_type="qa",
        proposed_scorer="exact_match",
        warnings=["column 'answer' has 3 empty rows"],
    )

    with patch(
        "prunequest.orchestrator.preflight.StrategyResolver.resolve",
        return_value=(PruningStrategy.JOINT, "test", report),
    ), patch(
        "prunequest.orchestrator.preflight.HardwareInspector.inspect", return_value=hw
    ) as inspect_hardware, patch(
        "prunequest.orchestrator.preflight.HardwareInspector.resolve_device", return_value="cuda:1"
    ), patch(
        "prunequest.datasets.inspector.DatasetInspector.inspect", return_value=ds_report
    ):
        plan = PreflightChecker.plan(
            model_id="synthetic/model",
            device="cuda:1",
            dataset="custom.jsonl",
        )

    inspect_hardware.assert_called_once_with("runs/preview", device="cuda:1")
    assert plan.device == "cuda:1"
    assert "column 'answer' has 3 empty rows" in plan.warnings
    assert any("Free disk space" in w for w in plan.warnings)


def test_optimize_api_dry_run():
    # Test high-level Python API with dry_run=True
    result = optimize(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        benchmark="gsm8k",
        retain=0.99,
        dry_run=True,
    )
    assert isinstance(result, OptimizationResult)
    assert result.status == "dry_run_completed"
    assert result.strategy_used == "joint"
    assert result.best_checkpoint is None


def test_unified_optimizer_mocked_execution():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Mock JointIncrementalOptimizer to test lifecycle and standardized artifact promotion
        mock_joint_optimizer = MagicMock()
        mock_joint_optimizer.optimize.return_value = {
            "status": "completed",
            "baseline_params": 1000000,
            "baseline_accuracy": 0.90,
            "best_checkpoint": {
                "checkpoint_path": os.path.join(tmpdir, "checkpoints", "step_1"),
                "params_after": 850000,
                "accuracy": 0.895,
                "accuracy_retention_pct": 99.4,
            },
            "metrics": {"full_evaluations_executed": 3},
        }

        # Create mock checkpoint source directory with files
        ckpt_src = os.path.join(tmpdir, "checkpoints", "step_1")
        os.makedirs(ckpt_src, exist_ok=True)
        with open(os.path.join(ckpt_src, "config.json"), "w") as f:
            f.write("{}")
        with open(os.path.join(ckpt_src, "model.safetensors"), "w") as f:
            f.write("mock_weights")

        with patch("prunequest.sweep.optimizer.JointIncrementalOptimizer", return_value=mock_joint_optimizer), \
             patch("prunequest.flap.export.validator.CheckpointValidator.validate", return_value=(True, "Reload test passed")):

            result = UnifiedOptimizer.optimize(
                model="Qwen/Qwen2.5-0.5B-Instruct",
                benchmark="gsm8k",
                retain=0.99,
                preset="quick",
                strategy="joint",
                device="cpu",
                output=tmpdir,
                dry_run=False,
            )

            assert result.status == "completed"
            assert result.original_params == 1000000
            assert result.final_params == 850000
            assert result.params_pruned == 150000
            assert result.reload_verified is True

            # Verify standardized artifacts exist in tmpdir
            canonical_best = os.path.join(tmpdir, "best")
            assert os.path.exists(canonical_best)
            assert os.path.exists(os.path.join(canonical_best, "config.json"))
            assert os.path.exists(os.path.join(canonical_best, "model.safetensors"))

            manifest_file = os.path.join(tmpdir, "manifest.json")
            assert os.path.exists(manifest_file)
            with open(manifest_file) as f:
                manifest_data = json.load(f)
            assert manifest_data["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
            assert manifest_data["results"]["final_parameters"] == 850000

            results_file = os.path.join(tmpdir, "results.json")
            assert os.path.exists(results_file)
            with open(results_file) as f:
                res_data = json.load(f)
            assert res_data["status"] == "completed"
            assert res_data["parameters_pruned"] == 150000

            report_file = os.path.join(tmpdir, "report.md")
            assert os.path.exists(report_file)
            with open(report_file) as f:
                report_content = f.read()
            assert "PruneQuest Optimization Report" in report_content


@pytest.mark.parametrize(
    ("config_type", "optimizer_path", "optimizer_method", "strategy"),
    [
        (JointSweepConfig, "prunequest.sweep.optimizer.JointIncrementalOptimizer", "optimize", "joint"),
        (FLAPConfig, "prunequest.flap.core.optimizer.FLAPOptimizer", "optimize", "flap"),
        (PruneQuestConfig, "prunequest.core.controller.SearchController", "resume", "block"),
    ],
)
def test_resume_uses_saved_configuration_and_original_run_id(
    tmp_path, config_type, optimizer_path, optimizer_method, strategy
):
    from prunequest.events.models import EventCategory, EventPhase, OptimizationEvent

    run_dir = tmp_path / "custom-output"
    run_dir.mkdir()
    spec = run_dir / "resolved_spec.yaml"
    spec.write_text("name: original-benchmark\n")
    cfg = config_type(output_dir=str(run_dir), reports_dir=str(run_dir / "reports"))
    cfg.model.model_id = "original/model"
    cfg.model.device = "cpu"
    if strategy == "block":
        cfg.benchmark.name = str(spec)
        cfg.pruning.retain = 0.97321
        cfg.pruning.max_iterations = 12
    else:
        cfg.evaluation.benchmark = str(spec)
        cfg.evaluation.batch_size = 4
        cfg.calibration.dataset_name = "original-calibration"
        cfg.pruning.retention = 0.97321
        if strategy == "joint":
            cfg.pruning.max_iterations = 12
    config_path = run_dir / "resolved_config.yaml"
    cfg.to_yaml(str(config_path))
    original_config = config_path.read_bytes()

    manifest = run_dir / "manifest.json"
    manifest.write_text(json.dumps({
        "run_id": "original-run",
        "status": "interrupted",
        "timestamp": "2025-01-01T00:00:00Z",
        "dataset": {"source": "original.jsonl", "format": "jsonl"},
    }))
    log_path = run_dir / "events.jsonl"
    last_event = OptimizationEvent.create(
        "original-run", 7, EventCategory.RUN_INTERRUPTED, EventPhase.INTERRUPTED,
    )
    log_path.write_text(last_event.to_json() + "\n")

    with (
        patch(optimizer_path) as optimizer,
        patch.object(PreflightChecker, "plan") as preflight,
        patch("prunequest.reporting.UnifiedReportGenerator.generate_all_reports", return_value={}),
    ):
        instance = optimizer.return_value
        instance.baseline_params = 1000
        instance.baseline_accuracy = 0.8
        instance.tracker.get_baseline.return_value = {"accuracy": 0.8, "params_after": 1000}
        getattr(instance, optimizer_method).return_value = {"status": "completed"}
        result = UnifiedOptimizer.optimize(
            model="wrong/model",
            device="cuda:0",
            retain=0.5,
            max_iterations=99,
            dataset="original.jsonl",
            output=str(run_dir),
            config=str(config_path),
            resume_run_id="original-run",
            no_progress=True,
        )

    preflight.assert_not_called()
    assert optimizer.call_args.args[0].model_dump() == cfg.model_dump()
    if strategy == "joint":
        instance.optimize.assert_called_once_with(max_iterations=None, resume=True)
    elif strategy == "flap":
        instance.optimize.assert_called_once_with(resume=True)
    else:
        instance.resume.assert_called_once_with(progress_callback=None)
        instance.run.assert_not_called()
    assert config_path.read_bytes() == original_config
    assert spec.read_text() == "name: original-benchmark\n"
    assert result.run_id == "original-run"
    assert result.strategy_used == strategy
    saved = json.loads(manifest.read_text())
    assert saved["run_id"] == "original-run"
    assert saved["model_id"] == "original/model"
    assert saved["retention_target"] == 0.97321
    assert saved["timestamp"] == "2025-01-01T00:00:00Z"
    assert saved["dataset"] == {"source": "original.jsonl", "format": "jsonl"}
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert events[1]["event_type"] == "run_resumed"
    assert [event["sequence"] for event in events] == list(range(7, 7 + len(events)))
    assert {event["run_id"] for event in events} == {"original-run"}


def test_optimizer_blocks_insufficient_disk_before_building_config(tmp_path):
    output = tmp_path / "new-run"
    plan = MagicMock(
        disk_sufficient=False,
        free_disk_gb=0.5,
        disk_needed_gb=1.25,
        output_dir=str(output),
        strategy=PruningStrategy.JOINT,
        parameter_count=1000,
    )
    with (
        patch.object(PreflightChecker, "plan", return_value=plan),
        patch.object(PreflightChecker, "render_plan"),
        patch.object(AutoConfigBuilder, "build") as build,
    ):
        with pytest.raises(ValueError, match="0.50 GB available, 1.25 GB required"):
            UnifiedOptimizer.optimize(model="synthetic/model", output=str(output))
        result = UnifiedOptimizer.optimize(model="synthetic/model", output=str(output), dry_run=True)

    assert result.status == "dry_run_completed"
    build.assert_not_called()
    assert not output.exists()


def test_disk_space_inspection_checks_existing_output_ancestor(tmp_path):
    output = tmp_path / "new-runs" / "new-run"
    with patch(
        "prunequest.orchestrator.hardware.shutil.disk_usage",
        return_value=MagicMock(free=3 * 1024**3),
    ) as disk_usage:
        hardware = HardwareInspector.inspect(str(output))

    disk_usage.assert_called_once_with(tmp_path)
    assert hardware.free_disk_gb == 3


def test_resolve_device_strips_whitespace_around_auto_and_none():
    fake_report = MagicMock(recommended_device="cuda:0")
    with patch.object(HardwareInspector, "inspect", return_value=fake_report) as inspect_mock:
        assert HardwareInspector.resolve_device(" auto ") == "cuda:0"
        assert HardwareInspector.resolve_device(" NONE ") == "cuda:0"
        assert HardwareInspector.resolve_device("   ") == "cuda:0"
    assert inspect_mock.call_count == 3


def test_auto_config_builder_preserves_none_batch_size_and_flap_time_budget(tmp_path):
    joint_cfg, _, _, _, _ = AutoConfigBuilder.build(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        preset="quick",
        strategy="joint",
        device="cpu",
        output_dir=str(tmp_path / "joint"),
    )
    assert joint_cfg.evaluation.batch_size is None

    flap_cfg, _, _, _, _ = AutoConfigBuilder.build(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        preset="quick",
        strategy="flap",
        device="cpu",
        output_dir=str(tmp_path / "flap"),
    )
    assert flap_cfg.evaluation.batch_size is None
    assert flap_cfg.pruning.time_budget_sec == 600

    explicit_flap_cfg, _, _, _, _ = AutoConfigBuilder.build(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        preset="balanced",
        strategy="flap",
        device="cpu",
        batch_size=8,
        output_dir=str(tmp_path / "flap_explicit"),
    )
    assert explicit_flap_cfg.evaluation.batch_size == 8
    assert explicit_flap_cfg.pruning.time_budget_sec is None
