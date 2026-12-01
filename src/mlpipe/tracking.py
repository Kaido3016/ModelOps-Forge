"""Experiment tracking with graceful MLflow fallback.

If MLflow is installed we log params/metrics/artifacts to it. If it is not,
we transparently fall back to a dependency-free, file-based tracker that writes
one JSON document per run under ``artifacts/tracking/``. Callers use the same
``start_run`` context manager either way, so the rest of the codebase never has
to care which backend is active.
"""

from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings

try:  # pragma: no cover - exercised implicitly depending on environment
    import mlflow

    _MLFLOW_AVAILABLE = True
except Exception:  # pragma: no cover
    _MLFLOW_AVAILABLE = False


def backend() -> str:
    """Return the active tracking backend name."""
    return "mlflow" if _MLFLOW_AVAILABLE else "file"


class _Run:
    """Uniform run handle used by both backends."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.artifacts: list[str] = []

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.update(params)
        if _MLFLOW_AVAILABLE:
            mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics.update(metrics)
        if _MLFLOW_AVAILABLE:
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

    def log_artifact(self, path: str | Path) -> None:
        self.artifacts.append(str(path))
        if _MLFLOW_AVAILABLE:
            mlflow.log_artifact(str(path))


@contextmanager
def start_run(experiment: str = "mlpipe", run_name: str | None = None):
    """Context manager that yields a uniform run handle for either backend."""
    settings.ensure_dirs()
    run_id = run_name or f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"

    if _MLFLOW_AVAILABLE:
        # MLflow 3.x deprecates the plain file store; use the recommended SQLite
        # backend so this works on both old and new MLflow without opting into a
        # maintenance-mode path. Artifacts land under ./mlruns (git-ignored).
        settings.tracking_dir.mkdir(parents=True, exist_ok=True)
        db_path = settings.tracking_dir / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_id):
            yield _Run(run_id)
        return

    run = _Run(run_id)
    try:
        yield run
    finally:
        doc = {
            "run_id": run.run_id,
            "experiment": experiment,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": "file",
            "params": run.params,
            "metrics": run.metrics,
            "artifacts": run.artifacts,
        }
        out = settings.tracking_dir / f"{run.run_id}.json"
        out.write_text(json.dumps(doc, indent=2, sort_keys=True))
