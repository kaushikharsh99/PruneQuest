"""
Lightweight single-GPU background task manager for Studio quantized exports
and baseline-vs-pruned prompt smoke tests (#224).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any, Callable, Dict, List, Optional
import uuid

ACTIVE_TASK_STATUSES = ("pending", "running", "cancelling")
MAX_RETAINED_TASKS = 50


class ExportTaskConflictError(Exception):
    """Raised when starting a task while another GPU task is active."""


@dataclass
class BackgroundTaskRecord:
    task_id: str
    run_id: str
    kind: str  # "quantize" | "prompt_test"
    status: str = "pending"  # pending, running, cancelling, completed, failed, cancelled
    progress_message: str = "Queued"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "kind": self.kind,
            "status": self.status,
            "progress_message": self.progress_message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
        }


class ExportTaskManager:
    """Thread-safe singleton enforcing single active export/prompt task on the GPU."""

    _instance: Optional["ExportTaskManager"] = None
    _class_lock = threading.Lock()

    def __new__(cls):
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        with self._class_lock:
            if self._initialized:
                return
            self._lock = threading.Lock()
            self._tasks: Dict[str, BackgroundTaskRecord] = {}
            self._active_task_id: Optional[str] = None
            self._initialized = True

    def get_active_task(self) -> Optional[BackgroundTaskRecord]:
        with self._lock:
            if self._active_task_id is None:
                return None
            task = self._tasks.get(self._active_task_id)
            if task and task.status in ACTIVE_TASK_STATUSES:
                return task
            return None

    def get_task(self, task_id: str, run_id: Optional[str] = None) -> Optional[BackgroundTaskRecord]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if run_id is not None and task.run_id != run_id:
                return None
            return task

    def list_tasks(self, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._tasks.values())
            if run_id is not None:
                items = [t for t in items if t.run_id == run_id]
            return [t.to_dict() for t in sorted(items, key=lambda t: t.created_at, reverse=True)]

    def start_task(
        self,
        *,
        run_id: str,
        kind: str,
        runner: Callable[[Callable[[str], None], Callable[[], bool]], Dict[str, Any]],
        initial_message: str = "Queued",
    ) -> BackgroundTaskRecord:
        with self._lock:
            if self._active_task_id is not None:
                active = self._tasks.get(self._active_task_id)
                if active and active.status in ACTIVE_TASK_STATUSES:
                    raise ExportTaskConflictError(
                        f"GPU busy: task '{active.task_id}' ({active.kind}) is currently {active.status}."
                    )

            self._prune_old_tasks()
            task = BackgroundTaskRecord(
                task_id=f"task_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                kind=kind,
                status="pending",
                progress_message=initial_message,
            )
            self._tasks[task.task_id] = task
            self._active_task_id = task.task_id

        thread = threading.Thread(
            target=self._run_task,
            args=(task, runner),
            daemon=True,
            name=f"ExportTask-{task.task_id}",
        )
        try:
            thread.start()
        except RuntimeError as exc:
            with self._lock:
                task.status = "failed"
                task.error = str(exc)
                task.finished_at = datetime.now(timezone.utc).isoformat()
                if self._active_task_id == task.task_id:
                    self._active_task_id = None
            raise
        return task

    def cancel_task(self, task_id: str, run_id: Optional[str] = None) -> Optional[BackgroundTaskRecord]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or (run_id is not None and task.run_id != run_id):
                return None
            if task.status not in ACTIVE_TASK_STATUSES:
                return task
            task._cancel_event.set()
            if task.status == "pending":
                task.status = "cancelled"
                task.progress_message = "Cancelled before starting"
                task.finished_at = datetime.now(timezone.utc).isoformat()
                if self._active_task_id == task.task_id:
                    self._active_task_id = None
            else:
                task.status = "cancelling"
                task.progress_message = "Cancellation requested"
            return task

    def reset(self) -> None:
        with self._lock:
            self._tasks.clear()
            self._active_task_id = None

    def _prune_old_tasks(self) -> None:
        terminal = [
            t for t in self._tasks.values()
            if t.status not in ACTIVE_TASK_STATUSES
        ]
        if len(terminal) < MAX_RETAINED_TASKS:
            return
        terminal.sort(key=lambda t: t.created_at)
        for old in terminal[: len(terminal) - MAX_RETAINED_TASKS + 1]:
            self._tasks.pop(old.task_id, None)

    def _run_task(
        self,
        task: BackgroundTaskRecord,
        runner: Callable[[Callable[[str], None], Callable[[], bool]], Dict[str, Any]],
    ) -> None:
        def _set_progress(message: str) -> None:
            with self._lock:
                if task.status in ("pending", "running"):
                    task.progress_message = message

        with self._lock:
            if task.is_cancelled():
                task.status = "cancelled"
                task.progress_message = "Cancelled before starting"
                task.finished_at = datetime.now(timezone.utc).isoformat()
                if self._active_task_id == task.task_id:
                    self._active_task_id = None
                return
            task.status = "running"
            task.started_at = datetime.now(timezone.utc).isoformat()
            task.progress_message = "Running"

        try:
            result = runner(_set_progress, task.is_cancelled)
            with self._lock:
                task.finished_at = datetime.now(timezone.utc).isoformat()
                if task.is_cancelled():
                    task.status = "cancelled"
                    task.progress_message = "Cancelled"
                    task.result = None
                else:
                    task.status = "completed"
                    task.progress_message = "Completed"
                    task.result = result
        except Exception as exc:
            with self._lock:
                task.finished_at = datetime.now(timezone.utc).isoformat()
                if task.is_cancelled():
                    task.status = "cancelled"
                    task.progress_message = "Cancelled"
                else:
                    task.status = "failed"
                    task.progress_message = "Failed"
                    task.error = str(exc)
        finally:
            with self._lock:
                if self._active_task_id == task.task_id:
                    self._active_task_id = None
