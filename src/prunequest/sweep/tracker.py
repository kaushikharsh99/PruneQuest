"""
Experiment tracker and Pareto frontier manager for Full Sweep Joint Optimizer.
Tracks trial outcomes, execution metrics, and quantifies saved evaluation compute.
"""

from typing import Dict, Any, List, Optional
import os
import sqlite3
import time
from datetime import datetime, timezone

from prunequest.core.tracking import ensure_iterations_schema


class JointExperimentTracker:
    """
    Persists joint optimization trials into SQLite, tracks Pareto frontiers,
    and quantifies evaluation work saved by joint candidate grouping and cheap screening.
    """

    def __init__(self, run_dir: str, benchmark_name: Optional[str] = None, metric_name: Optional[str] = None):
        self.run_dir = run_dir
        self.benchmark_name = benchmark_name
        self.metric_name = metric_name
        os.makedirs(run_dir, exist_ok=True)
        self.db_path = os.path.join(run_dir, "experiments.db")

        # In-memory tracking
        self.records: List[Dict[str, Any]] = []
        self.pareto_frontier: List[Dict[str, Any]] = []
        self.evaluations_saved_by_joint: int = 0
        self.evaluations_saved_by_screening: int = 0
        self.total_full_evaluations: int = 0

        self._init_db()
        self._load_existing_records()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            ensure_iterations_schema(conn)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trials (
                    trial_id TEXT PRIMARY KEY,
                    iteration INTEGER,
                    action_type TEXT,
                    parent_id TEXT,
                    params_before INTEGER,
                    params_after INTEGER,
                    params_removed INTEGER,
                    param_retention_pct REAL,
                    screening_loss REAL,
                    accuracy REAL,
                    accuracy_retention_pct REAL,
                    status TEXT,
                    rejection_reason TEXT,
                    checkpoint_path TEXT,
                    elapsed_time_sec REAL,
                    created_at REAL,
                    benchmark TEXT,
                    benchmark_metric TEXT,
                    block_idx INTEGER
                )
            """)
            columns = {row[1] for row in cursor.execute("PRAGMA table_info(trials)")}
            if "benchmark" not in columns:
                cursor.execute("ALTER TABLE trials ADD COLUMN benchmark TEXT")
            if "benchmark_metric" not in columns:
                cursor.execute("ALTER TABLE trials ADD COLUMN benchmark_metric TEXT")
            if "block_idx" not in columns:
                cursor.execute("ALTER TABLE trials ADD COLUMN block_idx INTEGER")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            if self.benchmark_name:
                cursor.execute(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES ('benchmark', ?)",
                    (self.benchmark_name,),
                )
            if self.metric_name:
                cursor.execute(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES ('benchmark_metric', ?)",
                    (self.metric_name,),
                )
            conn.commit()

    def set_benchmark(self, benchmark_name: str, metric_name: str):
        if self.benchmark_name == benchmark_name and self.metric_name == metric_name:
            return
        self.benchmark_name = benchmark_name
        self.metric_name = metric_name
        with sqlite3.connect(self.db_path) as conn:
            ensure_iterations_schema(conn)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES ('benchmark', ?)",
                (benchmark_name,),
            )
            cursor.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES ('benchmark_metric', ?)",
                (metric_name,),
            )
            conn.commit()

    def _load_existing_records(self):
        """Loads historical trials from SQLite to populate in-memory state on resume."""
        if not os.path.exists(self.db_path):
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            query = "SELECT * FROM trials"
            params = ()
            if self.benchmark_name:
                query += " WHERE (benchmark IS NULL OR benchmark = ?)"
                params = (self.benchmark_name,)
                if self.metric_name:
                    query += " AND (benchmark_metric IS NULL OR benchmark_metric = ?)"
                    params += (self.metric_name,)
            query += " ORDER BY created_at ASC, rowid ASC"
            cursor.execute(query, params)
            for row in cursor.fetchall():
                rec = dict(row)
                self.records.append(rec)
                status = rec.get("status")
                if status == "accepted":
                    self.update_pareto_frontier(rec)
                    if rec.get("action_type") == "joint":
                        self.record_joint_evaluation_savings()
                if status in {"accepted", "rejected_retention"}:
                    self.record_full_evaluation()
                elif status == "rejected_screen":
                    self.record_screening_rejection_savings()

    def log_trial(self, record: Dict[str, Any]):
        """Records a trial into memory and SQLite."""
        record = dict(record)
        record.setdefault("benchmark", self.benchmark_name)
        record.setdefault("benchmark_metric", self.metric_name)
        trial_id = record.get("trial_id", f"trial_{len(self.records)}")
        existing_ids = {r.get("trial_id") for r in self.records}
        if trial_id != "baseline" and trial_id in existing_ids:
            attempt = 2
            while f"{trial_id}_attempt_{attempt}" in existing_ids:
                attempt += 1
            trial_id = f"{trial_id}_attempt_{attempt}"
            record["trial_id"] = trial_id
        self.records.append(record)
        with sqlite3.connect(self.db_path) as conn:
            ensure_iterations_schema(conn)
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO trials (
                    trial_id, iteration, action_type, parent_id,
                    params_before, params_after, params_removed, param_retention_pct,
                    screening_loss, accuracy, accuracy_retention_pct,
                    status, rejection_reason, checkpoint_path,
                    elapsed_time_sec, created_at, benchmark, benchmark_metric, block_idx
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.get("trial_id", f"trial_{len(self.records)}"),
                record.get("iteration", 0),
                record.get("action_type", "joint"),
                record.get("parent_id", "baseline"),
                record.get("params_before", 0),
                record.get("params_after", 0),
                record.get("params_removed", 0),
                record.get("param_retention_pct", 100.0),
                record.get("screening_loss", 0.0),
                record.get("accuracy", 0.0),
                record.get("accuracy_retention_pct", 100.0),
                record.get("status", "pending"),
                str(record.get("rejection_reason", "")),
                str(record.get("checkpoint_path", "")),
                float(record.get("elapsed_time_sec", 0.0)),
                time.time(),
                record.get("benchmark"),
                record.get("benchmark_metric"),
                record.get("block_idx"),
            ))
            # Mirror into canonical `iterations` table for UnifiedReportGenerator parity
            now_iso = datetime.now(timezone.utc).isoformat()
            trial_id = record.get("trial_id", f"trial_{len(self.records)}")
            cursor.execute("""
                INSERT OR REPLACE INTO iterations (
                    iteration_id, experiment_name, parent_id, pruning_type,
                    operation_description, params_before, params_after,
                    params_removed, param_retention_pct, stage, sample_size,
                    num_correct, accuracy, accuracy_ci_lower, accuracy_ci_upper,
                    accuracy_retention_pct, tokens_per_sec, peak_vram_gb,
                    elapsed_time_sec, status, rejection_reason, checkpoint_path,
                    timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trial_id,
                "jipo",
                record.get("parent_id", "baseline"),
                record.get("action_type", "joint"),
                record.get("operation_description", f"{record.get('action_type', 'joint')} iter {record.get('iteration', 0)}"),
                record.get("params_before", 0),
                record.get("params_after", 0),
                record.get("params_removed", 0),
                record.get("param_retention_pct", 100.0),
                record.get("stage", "validation"),
                0,
                0,
                record.get("accuracy", 0.0),
                0.0,
                0.0,
                record.get("accuracy_retention_pct", 100.0),
                0.0,
                0.0,
                float(record.get("elapsed_time_sec", 0.0)),
                record.get("status", "pending"),
                str(record.get("rejection_reason", "")),
                str(record.get("checkpoint_path", "")),
                now_iso,
            ))
            conn.commit()

        if record.get("status") == "accepted":
            self.update_pareto_frontier(record)

    def record_joint_evaluation_savings(self):
        """Called when a joint candidate passes: saved 1 full evaluation."""
        self.evaluations_saved_by_joint += 1

    def record_screening_rejection_savings(self):
        """Called when cheap screening rejects a poor candidate early without full benchmark validation."""
        self.evaluations_saved_by_screening += 1

    def record_full_evaluation(self):
        """Tracks executed full benchmark generation evaluations."""
        self.total_full_evaluations += 1

    def update_pareto_frontier(self, record: Dict[str, Any]):
        """
        Maintains non-dominated set of checkpoints.
        Candidate A dominates B if A has fewer params and >= accuracy.
        """
        params = record.get("params_after", 0)
        acc = record.get("accuracy", 0.0)

        # Check if dominated
        is_dominated = False
        for p in self.pareto_frontier:
            if p["params_after"] <= params and p["accuracy"] >= acc:
                if p["params_after"] < params or p["accuracy"] > acc:
                    is_dominated = True
                    break

        if not is_dominated:
            # Remove any members dominated by this new record
            self.pareto_frontier = [
                p for p in self.pareto_frontier
                if not (params <= p["params_after"] and acc >= p["accuracy"] and (params < p["params_after"] or acc > p["accuracy"]))
            ]
            self.pareto_frontier.append(record)

    def get_baseline(self) -> Optional[Dict[str, Any]]:
        """Returns baseline record if already established in SQLite DB."""
        if not os.path.exists(self.db_path):
            return None
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            query = "SELECT * FROM trials WHERE trial_id = 'baseline' AND status = 'accepted'"
            params = ()
            if self.benchmark_name:
                query += " AND (benchmark IS NULL OR benchmark = ?)"
                params = (self.benchmark_name,)
                if self.metric_name:
                    query += " AND (benchmark_metric IS NULL OR benchmark_metric = ?)"
                    params += (self.metric_name,)
            cursor.execute(query, params)
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None

    def get_latest_accepted(self) -> Optional[Dict[str, Any]]:
        """Returns the latest accepted checkpoint record that exists on disk."""
        if not os.path.exists(self.db_path):
            return None
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            query = (
                "SELECT * FROM trials WHERE status = 'accepted' AND trial_id != 'baseline' AND checkpoint_path != ''"
            )
            params = ()
            if self.benchmark_name:
                query += " AND (benchmark IS NULL OR benchmark = ?)"
                params = (self.benchmark_name,)
                if self.metric_name:
                    query += " AND (benchmark_metric IS NULL OR benchmark_metric = ?)"
                    params += (self.metric_name,)
            query += " ORDER BY iteration DESC, created_at DESC"
            cursor.execute(query, params)
            rows = cursor.fetchall()
            for row in rows:
                rec = dict(row)
                ckpt_path = rec.get("checkpoint_path", "")
                if ckpt_path:
                    candidate_paths = [
                        ckpt_path,
                        os.path.join(self.run_dir, ckpt_path),
                        os.path.join(self.run_dir, "checkpoints", os.path.basename(ckpt_path)),
                    ]
                    resolved_path = None
                    for cp in candidate_paths:
                        if os.path.exists(cp):
                            resolved_path = os.path.abspath(cp)
                            break
                    if resolved_path:
                        weights_safetensors = os.path.join(resolved_path, "model.safetensors")
                        weights_bin = os.path.join(resolved_path, "pytorch_model.bin")
                        weights_index = os.path.join(resolved_path, "model.safetensors.index.json")
                        if os.path.exists(weights_safetensors) or os.path.exists(weights_bin) or os.path.exists(weights_index):
                            rec["checkpoint_path"] = resolved_path
                            return rec
        return None

    def get_best_pareto_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Returns the accepted checkpoint with greatest parameter reduction that satisfied retention."""
        accepted = [r for r in self.records if r.get("status") == "accepted" and r.get("checkpoint_path")]
        pruned_accepted = [r for r in accepted if r.get("checkpoint_path") != "unpruned_baseline"]
        if pruned_accepted:
            pruned_accepted.sort(key=lambda x: x["params_after"])
            return pruned_accepted[0]
        if accepted:
            accepted.sort(key=lambda x: x["params_after"])
            return accepted[0]
        return None

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Returns aggregated efficiency and search metrics."""
        return {
            "total_trials": len(self.records),
            "accepted_trials": sum(1 for r in self.records if r.get("status") == "accepted"),
            "full_evaluations_executed": self.total_full_evaluations,
            "evaluations_saved_by_joint": self.evaluations_saved_by_joint,
            "evaluations_saved_by_screening": self.evaluations_saved_by_screening,
            "total_evaluations_saved": self.evaluations_saved_by_joint + self.evaluations_saved_by_screening,
            "pareto_points": len(self.pareto_frontier),
        }
