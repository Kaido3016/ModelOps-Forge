"""Data-drift monitoring via the Population Stability Index (PSI).

PSI is the standard, model-agnostic metric for tabular drift. For each numeric
feature we bin the training ("expected") distribution into quantile buckets and
compare the proportion of a new batch ("actual") that lands in each bucket::

    PSI = sum( (actual% - expected%) * ln(actual% / expected%) )

Common industry thresholds (used here):
    PSI < 0.10          -> no significant shift
    0.10 <= PSI < 0.25  -> moderate shift, investigate
    PSI >= 0.25         -> significant shift, likely retrain

The training distribution is captured at train time (``save_baseline``) so this
check needs no access to labels or the original training rows at serving time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import settings
from .data import NUMERIC_FEATURES

_BASELINE_FILE = "baseline.json"
MODERATE_THRESHOLD = 0.10
SIGNIFICANT_THRESHOLD = 0.25


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    severity: str  # "none" | "moderate" | "significant"


@dataclass
class DriftReport:
    drift_detected: bool
    n_features_drifted: int
    max_psi: float
    features: list[FeatureDrift]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _severity(psi: float) -> str:
    if psi >= SIGNIFICANT_THRESHOLD:
        return "significant"
    if psi >= MODERATE_THRESHOLD:
        return "moderate"
    return "none"


def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """PSI between an expected and an actual 1-D sample using quantile bins."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Quantile edges from the expected distribution; widen the outer edges so
    # unseen extreme values still fall inside a bin.
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if edges.size < 2:  # degenerate/constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    # Convert to proportions and floor to avoid division by / log of zero.
    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, None)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, None)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_baseline(df: pd.DataFrame, features: list[str] | None = None) -> dict[str, list[float]]:
    """Capture the reference samples used later for PSI comparison."""
    features = features or NUMERIC_FEATURES
    return {f: df[f].astype(float).tolist() for f in features}


def save_baseline(df: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or (settings.models_dir / _BASELINE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compute_baseline(df)))
    return path


def load_baseline(path: Path | None = None) -> dict[str, list[float]]:
    path = path or (settings.models_dir / _BASELINE_FILE)
    return json.loads(Path(path).read_text())


def detect_drift(
    baseline: dict[str, list[float]],
    new_batch: pd.DataFrame,
    n_bins: int = 10,
) -> DriftReport:
    """Compare a new batch against the stored baseline and build a report."""
    features: list[FeatureDrift] = []
    for feat, ref in baseline.items():
        if feat not in new_batch.columns:
            continue
        psi = population_stability_index(
            np.asarray(ref, dtype=float),
            new_batch[feat].astype(float).to_numpy(),
            n_bins=n_bins,
        )
        features.append(FeatureDrift(feature=feat, psi=round(psi, 6), severity=_severity(psi)))

    drifted = [f for f in features if f.severity != "none"]
    max_psi = max((f.psi for f in features), default=0.0)
    return DriftReport(
        drift_detected=bool(drifted),
        n_features_drifted=len(drifted),
        max_psi=max_psi,
        features=features,
    )
