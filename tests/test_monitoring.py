"""Drift monitoring: PSI is ~0 for same distribution, high for a shifted batch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlpipe.data import NUMERIC_FEATURES, generate_dataset
from mlpipe.monitoring import (
    compute_baseline,
    detect_drift,
    population_stability_index,
)


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    same = rng.normal(size=5000)
    assert population_stability_index(ref, same) < 0.1


def test_psi_high_for_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(loc=0, scale=1, size=5000)
    shifted = rng.normal(loc=3, scale=1.5, size=5000)  # obvious mean+variance shift
    assert population_stability_index(ref, shifted) >= 0.25


def test_detect_drift_flags_obviously_drifted_batch():
    df = generate_dataset(n_samples=2000, seed=11)
    baseline = compute_baseline(df)

    drifted = df.copy()
    for col in NUMERIC_FEATURES:  # shove every numeric feature far off-baseline
        drifted[col] = drifted[col] + 5.0

    report = detect_drift(baseline, drifted)
    assert report.drift_detected is True
    assert report.n_features_drifted == len(NUMERIC_FEATURES)
    assert report.max_psi >= 0.25
    assert all(f.severity == "significant" for f in report.features)


def test_detect_drift_clean_batch_not_flagged():
    df = generate_dataset(n_samples=3000, seed=12)
    baseline = compute_baseline(df.iloc[:1500])
    clean = pd.DataFrame(df.iloc[1500:])  # same distribution, different rows

    report = detect_drift(baseline, clean)
    assert report.drift_detected is False
    assert report.n_features_drifted == 0
