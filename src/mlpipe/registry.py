"""A minimal, filesystem-backed model registry.

Layout::

    models/
      v1/  model.joblib  metrics.json  model_card.md
      v2/  ...
      current.txt        # single line: the promoted version, e.g. "v2"

This is intentionally simple -- no database, no server. It captures the ideas
that matter for an interview: immutable versioned artifacts, a mutable
"current"/production pointer, and a load-latest helper.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from .config import settings

_VERSION_RE = re.compile(r"^v(\d+)$")
_MODEL_FILE = "model.joblib"
_METRICS_FILE = "metrics.json"
_CARD_FILE = "model_card.md"
_POINTER_FILE = "current.txt"


@dataclass
class ModelHandle:
    """A loaded model plus its metadata."""

    version: str
    pipeline: Pipeline
    metrics: dict[str, Any]
    path: Path


def _models_dir() -> Path:
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    return settings.models_dir


def list_versions() -> list[str]:
    """All registered versions, oldest first (v1, v2, ...)."""
    root = _models_dir()
    versions = [p.name for p in root.iterdir() if p.is_dir() and _VERSION_RE.match(p.name)]
    return sorted(versions, key=lambda v: int(_VERSION_RE.match(v).group(1)))


def next_version() -> str:
    versions = list_versions()
    if not versions:
        return "v1"
    latest = int(_VERSION_RE.match(versions[-1]).group(1))
    return f"v{latest + 1}"


def register_model(
    pipeline: Pipeline,
    metrics: dict[str, Any],
    model_card: str,
    promote: bool = True,
) -> str:
    """Persist a fitted pipeline as a new immutable version.

    Returns the assigned version string (e.g. ``"v3"``). If ``promote`` is
    True, the ``current`` pointer is advanced to this version.
    """
    version = next_version()
    vdir = _models_dir() / version
    vdir.mkdir(parents=True, exist_ok=False)

    joblib.dump(pipeline, vdir / _MODEL_FILE)
    (vdir / _METRICS_FILE).write_text(json.dumps(metrics, indent=2, sort_keys=True))
    (vdir / _CARD_FILE).write_text(model_card)

    if promote:
        set_current(version)
    return version


def set_current(version: str) -> None:
    if version not in list_versions():
        raise ValueError(f"Cannot promote unknown version: {version!r}")
    (_models_dir() / _POINTER_FILE).write_text(version + "\n")


def get_current_version() -> str | None:
    pointer = _models_dir() / _POINTER_FILE
    if pointer.exists():
        v = pointer.read_text().strip()
        if v in list_versions():
            return v
    versions = list_versions()
    return versions[-1] if versions else None


def load_model(version: str | None = None) -> ModelHandle:
    """Load a specific version, or the current/latest one when omitted."""
    version = version or get_current_version()
    if version is None:
        raise FileNotFoundError(
            "No model registered yet. Run training first: `python -m mlpipe.train`."
        )
    vdir = _models_dir() / version
    if not vdir.exists():
        raise FileNotFoundError(f"Model version not found: {version}")

    pipeline = joblib.load(vdir / _MODEL_FILE)
    metrics_path = vdir / _METRICS_FILE
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return ModelHandle(version=version, pipeline=pipeline, metrics=metrics, path=vdir)
