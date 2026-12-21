"""
Unit tests for the PruneQuest Unified Reporting Engine (UX Release B).
Tests offline report regeneration, Markdown formats, CSV candidate history,
and true non-dominated Pareto frontier computations.
"""

import csv
import os
import json
import sqlite3
import tempfile
from prunequest.runs import RunManager
from prunequest.core.tracking import ensure_iterations_schema
from prunequest.reporting import UnifiedReportGenerator
from tests.fixtures.runs import create_mock_run


def test_pareto_frontier_calculation():
    # Test true non-dominated frontier:
    # Point A: 1,000,000 params, 95% acc (baseline)
    # Point B: 900,000 params, 94.5% acc (accepted) -> non-dominated
    # Point C: 850,000 params, 93.0% acc (accepted) -> non-dominated
    # Point D: 850,000 params, 91.0% acc (dominated by C because same params but lower acc)
    # Point E: 900,000 params, 94.0% acc (dominated by B because same params but lower acc)

    records = [
        {"params_after": 1000000, "accuracy": 0.950, "status": "baseline"},
        {"params_after": 900000, "accuracy": 0.945, "status": "accepted"},
        {"params_after": 900000, "accuracy": 0.940, "status": "rejected"},
        {"params_after": 850000, "accuracy": 0.930, "status": "accepted"},
        {"params_after": 850000, "accuracy": 0.910, "status": "rejected"},
        {"params_after": 700000, "accuracy": 0.900, "status": "rejected_retention"},
        {"params_after": 600000, "accuracy": 0.000, "status": "rejected_screen"},
    ]

    pareto = UnifiedReportGenerator._compute_pareto_frontier(records)
    # Pareto set should contain Point A (1000k, 0.95), Point B (900k, 0.945), and Point C (850k, 0.930)
    assert len(pareto) == 3
    accuracies = [p["accuracy"] for p in pareto]
    assert 0.950 in accuracies
    assert 0.945 in accuracies
    assert 0.930 in accuracies
    # Dominated points must not appear
    assert 0.940 not in accuracies
    assert 0.910 not in accuracies


def test_events_fallback_survives_a_malformed_line():
    # A malformed events.jsonl line between two valid candidate events must
    # not hide the valid events that follow it (#50).
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "malformed_events_run")
        events_path = os.path.join(run_dir, "events.jsonl")

        accepted = {
            "event_type": "candidate_accepted",
            "payload": {"candidate_index": 1, "params_after": 950000, "accuracy": 0.895},
        }
        rejected = {
            "event_type": "candidate_rejected",
            "payload": {
                "candidate_index": 2,
                "params_after": 900000,
                "accuracy": 0.85,
                "reason": "below retention target",
            },
        }
        with open(events_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(accepted) + "\n")
            f.write('{"event_type": "candidate_accepted", "payload": {truncated\n')
            f.write(json.dumps(rejected) + "\n")

        run_details = RunManager.get_run(run_dir)
        records = UnifiedReportGenerator._extract_candidate_records(run_details)

        # Both valid candidates stay visible; only the malformed line is skipped.
        assert [r["iteration_id"] for r in records] == ["cand_1", "cand_2"]
        assert [r["status"] for r in records] == ["accepted", "rejected"]

        # Offline regeneration still completes with both candidates.
        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["detailed"], "r", encoding="utf-8") as f:
            detailed_content = f.read()
        assert "`cand_1`" in detailed_content
        assert "`cand_2`" in detailed_content
        assert "**Actual Full Evaluations Executed:** 2" in detailed_content
        assert "**Accepted Pruning Operations:** 1" in detailed_content
        assert "**Rejected Candidates (Rolled Back):** 1" in detailed_content


def test_offline_report_recovers_legacy_joint_trials():
    # Legacy Joint trackers can have trials but no canonical iterations table.
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "joint_trials")
        db_path = os.path.join(run_dir, "experiments.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                CREATE TABLE trials (
                    trial_id TEXT PRIMARY KEY, action_type TEXT,
                    params_before INTEGER, params_after INTEGER, param_retention_pct REAL,
                    accuracy REAL, accuracy_retention_pct REAL, status TEXT,
                    rejection_reason TEXT, checkpoint_path TEXT, created_at REAL
                )
            """)
            conn.executemany("INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
                ("joint_second", "Block", 950000, 900000, 90.0, 0.85, 94.4, "rejected", "retention", "", 2.0),
                ("joint_first", "Width", 1000000, 950000, 95.0, 0.895, 99.4, "accepted", "", "best", 1.0),
            ])

        run_details = RunManager.get_run(run_dir)
        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["detailed"], encoding="utf-8") as f:
            detailed = f.read()
        assert detailed.index("`joint_first` | Width") < detailed.index("`joint_second` | Block")
        assert "`cand_1`" not in detailed
        with open(reports["history_csv"], encoding="utf-8", newline="") as f:
            first, second = csv.DictReader(f)
        assert first["iteration_id"] == "joint_first"
        assert first["status"] == "accepted"
        assert first["checkpoint_path"] == "best"
        assert float(first["accuracy"]) == 0.895
        assert second["iteration_id"] == "joint_second"
        assert second["status"] == "rejected"
        assert second["rejection_reason"] == "retention"

        # An empty iterations table also falls back; a populated one takes precedence.
        with sqlite3.connect(db_path) as conn:
            ensure_iterations_schema(conn)
        assert [
            row["iteration_id"] for row in UnifiedReportGenerator._extract_candidate_records(run_details)
        ] == ["joint_first", "joint_second"]
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                INSERT INTO iterations (iteration_id, operation_description, timestamp)
                VALUES ('canonical', 'Canonical action', '2026-01-01T00:00:00Z')
            """)
        records = UnifiedReportGenerator._extract_candidate_records(run_details)
        assert [row["iteration_id"] for row in records] == ["canonical"]
        assert records[0]["operation_description"] == "Canonical action"


def test_candidate_descriptions_cannot_split_report_table_rows():
    # A description carrying both a pipe and a line break must stay inside one
    # Markdown table cell instead of opening extra columns or splitting its row (#53).
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "markdown_escape_run")
        events_path = os.path.join(run_dir, "events.jsonl")
        with open(events_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "event_type": "candidate_accepted",
                "payload": {
                    "candidate_index": 1,
                    "params_after": 950000,
                    "accuracy": 0.895,
                    "action_type": "Prune MLP blocks | layers 2-4\nkeeping heads",
                },
            }) + "\n")

        run_details = RunManager.get_run(run_dir)
        reports = UnifiedReportGenerator.generate_all_reports(run_details)

        with open(reports["detailed"], "r", encoding="utf-8") as f:
            detailed = f.read()
        row = next(line for line in detailed.splitlines() if "`cand_1`" in line)
        # The pipe is escaped and the line break becomes <br>.
        assert "Prune MLP blocks \\| layers 2-4<br>keeping heads" in row
        # Ignoring the escaped pipe, the candidate row still holds exactly six columns.
        cells = row.replace("\\|", "").split("|")
        assert len(cells) == 8

        # The CSV history keeps the original description text untouched.
        with open(reports["history_csv"], "r", encoding="utf-8") as f:
            csv_content = f.read()
        assert "Prune MLP blocks | layers 2-4\nkeeping heads" in csv_content


def test_offline_report_regeneration():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "report_regen_run", compression_pct=20.0, retention_pct=98.5)

        # Fixture records a checkpoint path but doesn't create the dir.
        os.makedirs(os.path.join(run_dir, "best"), exist_ok=True)

        run_details = RunManager.get_run(run_dir)
        reports = UnifiedReportGenerator.generate_all_reports(run_details)

        # Check generated artifacts
        assert os.path.exists(reports["summary"])
        assert os.path.exists(reports["detailed"])
        assert os.path.exists(reports["history_csv"])

        with open(reports["summary"], "r", encoding="utf-8") as f:
            summary_content = f.read()
        assert "PruneQuest — Optimization Summary" in summary_content
        assert "-20.00%" in summary_content
        assert "AutoModelForCausalLM.from_pretrained" in summary_content

        with open(reports["detailed"], "r", encoding="utf-8") as f:
            detailed_content = f.read()
        assert "PruneQuest — Detailed Experiment Report" in detailed_content
        assert "Optimizer Efficiency Accounting" in detailed_content

        with open(reports["history_csv"], "r", encoding="utf-8") as f:
            csv_content = f.read()
        assert "iteration_id" in csv_content


def test_results_without_history_do_not_count_as_candidate_decisions():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "summary_only_run")
        os.remove(os.path.join(run_dir, "events.jsonl"))

        run_details = RunManager.get_run(run_dir)
        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["detailed"], encoding="utf-8") as f:
            detailed = f.read()

        unavailable = "Unavailable (no candidate history)"
        assert f"**Actual Full Evaluations Executed:** {unavailable}" in detailed
        assert f"**Accepted Pruning Operations:** {unavailable}" in detailed
        assert f"**Rejected Candidates (Rolled Back):** {unavailable}" in detailed
        assert "`best` | Optimized via JOINT" in detailed
        with open(reports["history_csv"], encoding="utf-8", newline="") as f:
            assert [
                (r["iteration_id"], r["status"]) for r in csv.DictReader(f)
            ] == [("baseline", "baseline"), ("best", "summary")]
        assert os.path.isfile(reports["accuracy_plot"])
        assert os.path.isfile(reports["pareto_plot"])
        points = UnifiedReportGenerator._compute_pareto_frontier([
            {"params_after": 100, "accuracy": 0.9, "status": "baseline"},
            {"params_after": 80, "accuracy": 0.8, "status": "summary"},
        ])
        assert [p["status"] for p in points] == ["baseline", "summary"]


def test_summary_omits_unavailable_checkpoint_loading() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "unavailable_checkpoint_run")

        run_details = RunManager.get_run(run_dir)
        assert run_details.best_checkpoint is None

        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["summary"], "r", encoding="utf-8") as f:
            summary_content = f.read()

        # Shouldn't show a placeholder path or loading instructions
        # when no checkpoint available
        assert "runs/.../best" not in summary_content
        assert "AutoModelForCausalLM.from_pretrained" not in summary_content
        assert "Best Validated Checkpoint" not in summary_content
        assert "**Status:** Not available" in summary_content


def test_summary_shows_unverified_checkpoint() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = create_mock_run(tmpdir, "unverified_checkpoint_run")

        checkpoint_path = os.path.join(run_dir, "best")
        os.makedirs(checkpoint_path, exist_ok=True)

        results_path = os.path.join(run_dir, "results.json")
        with open(results_path, "r", encoding="utf-8") as f:
            results_data = json.load(f)

        # Simulate available checkpoint that hasn't been verified
        results_data["reload_verified"] = False

        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results_data, f, indent=2)

        run_details = RunManager.get_run(run_dir)

        assert run_details.best_checkpoint == checkpoint_path
        assert run_details.reload_verified is False

        reports = UnifiedReportGenerator.generate_all_reports(run_details)
        with open(reports["summary"], "r", encoding="utf-8") as f:
            summary_content = f.read()

        # Still provide loading instructions without claiming verification.
        assert "NOT VERIFIED" in summary_content
        assert checkpoint_path in summary_content
        assert "AutoModelForCausalLM.from_pretrained" in summary_content
        assert "Best Validated Checkpoint" not in summary_content
