"""Resume behaviour for experiment databases created before benchmark tracking.

Rows written before the ``benchmark`` / ``benchmark_metric`` columns existed store NULL
in both columns. Filtering them out with ``benchmark = ?`` silently drops the baseline and
the latest accepted checkpoint, so a resume run restarts from scratch. These tests pin the
compatibility rule: legacy NULL rows stay visible to whichever benchmark is resumed.
"""

import sqlite3

import pytest

from prunequest.flap.core.tracker import ExperimentTracker
from prunequest.sweep.tracker import JointExperimentTracker

FLAP_LEGACY_COLUMNS = [
    "candidate_id TEXT PRIMARY KEY",
    "step_index INTEGER",
    "prune_ratio REAL",
    "params_before INTEGER",
    "params_after INTEGER",
    "params_removed INTEGER",
    "screening_loss REAL",
    "screening_ppl REAL",
    "accuracy REAL",
    "num_correct INTEGER",
    "sample_size INTEGER",
    "retention_pct REAL",
    "tokens_per_sec REAL",
    "peak_vram_gb REAL",
    "elapsed_sec REAL",
    "status TEXT",
    "rejection_reason TEXT",
    "checkpoint_path TEXT",
    "created_at TEXT",
]

SWEEP_LEGACY_COLUMNS = [
    "trial_id TEXT PRIMARY KEY",
    "iteration INTEGER",
    "action_type TEXT",
    "parent_id TEXT",
    "params_before INTEGER",
    "params_after INTEGER",
    "params_removed INTEGER",
    "param_retention_pct REAL",
    "screening_loss REAL",
    "accuracy REAL",
    "accuracy_retention_pct REAL",
    "status TEXT",
    "rejection_reason TEXT",
    "checkpoint_path TEXT",
    "elapsed_time_sec REAL",
    "created_at REAL",
]


def _create_legacy_table(db_path, table, columns):
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"CREATE TABLE {table} ({', '.join(columns)})")
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        assert "benchmark" not in existing
        assert "benchmark_metric" not in existing


def _insert(db_path, table, row):
    placeholders = ", ".join("?" for _ in row)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            f"INSERT INTO {table} ({', '.join(row)}) VALUES ({placeholders})",
            tuple(row.values()),
        )


def test_flap_tracker_resumes_legacy_rows_without_benchmark_columns(tmp_path):
    output_dir = tmp_path / "flap_legacy"
    output_dir.mkdir()
    db_path = output_dir / "experiments.db"

    _create_legacy_table(db_path, "iterations", FLAP_LEGACY_COLUMNS)
    _insert(
        db_path,
        "iterations",
        {
            "candidate_id": "baseline",
            "step_index": 0,
            "prune_ratio": 0.0,
            "accuracy": 0.42,
            "status": "baseline",
            "created_at": "2026-01-01T00:00:00Z",
        },
    )
    _insert(
        db_path,
        "iterations",
        {
            "candidate_id": "prune_0.10",
            "step_index": 1,
            "prune_ratio": 0.10,
            "accuracy": 0.40,
            "status": "accepted",
            "checkpoint_path": "/tmp/legacy-checkpoint",
            "created_at": "2026-01-01T01:00:00Z",
        },
    )

    tracker = ExperimentTracker(
        output_dir=str(output_dir), benchmark_name="gsm8k", metric_name="accuracy"
    )

    baseline = tracker.get_baseline()
    assert baseline is not None, "legacy baseline row must not be filtered out on resume"
    assert baseline["accuracy"] == pytest.approx(0.42)

    latest = tracker.get_latest_accepted()
    assert latest is not None, "legacy accepted row must not be filtered out on resume"
    assert latest["checkpoint_path"] == "/tmp/legacy-checkpoint"


def test_sweep_tracker_loads_legacy_trials_on_resume(tmp_path):
    run_dir = tmp_path / "sweep_legacy"
    run_dir.mkdir()
    db_path = run_dir / "experiments.db"

    _create_legacy_table(db_path, "trials", SWEEP_LEGACY_COLUMNS)
    _insert(
        db_path,
        "trials",
        {
            "trial_id": "trial_0",
            "iteration": 0,
            "action_type": "baseline",
            "accuracy": 0.37,
            "status": "baseline",
            "created_at": 1.0,
        },
    )

    tracker = JointExperimentTracker(
        run_dir=str(run_dir), benchmark_name="gsm8k", metric_name="accuracy"
    )

    assert len(tracker.records) == 1, "legacy trial rows must be loaded on resume"
    assert tracker.records[0]["accuracy"] == pytest.approx(0.37)


def test_tracker_still_separates_rows_tagged_with_other_benchmarks(tmp_path):
    output_dir = tmp_path / "flap_mixed"
    output_dir.mkdir()
    db_path = output_dir / "experiments.db"

    _create_legacy_table(db_path, "iterations", FLAP_LEGACY_COLUMNS)
    with sqlite3.connect(db_path) as conn:
        conn.execute("ALTER TABLE iterations ADD COLUMN benchmark TEXT")
        conn.execute("ALTER TABLE iterations ADD COLUMN benchmark_metric TEXT")

    _insert(
        db_path,
        "iterations",
        {
            "candidate_id": "baseline",
            "status": "baseline",
            "accuracy": 0.30,
            "benchmark": "humaneval",
            "benchmark_metric": "pass@1",
            "created_at": "2026-01-02T00:00:00Z",
        },
    )

    tracker = ExperimentTracker(
        output_dir=str(output_dir), benchmark_name="gsm8k", metric_name="accuracy"
    )

    assert tracker.get_baseline() is None, "rows tagged with another benchmark must stay excluded"
