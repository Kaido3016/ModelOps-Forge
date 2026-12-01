"""Data layer: determinism and schema."""

from __future__ import annotations

import pandas as pd

from mlpipe.data import (
    FEATURES,
    TARGET,
    PredictionRequest,
    generate_dataset,
    split_dataset,
)


def test_dataset_generation_is_deterministic():
    a = generate_dataset(n_samples=500, seed=7)
    b = generate_dataset(n_samples=500, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_dataset_has_expected_schema_and_signal():
    df = generate_dataset(n_samples=1000, seed=1)
    assert list(df.columns) == FEATURES + [TARGET]
    assert set(df[TARGET].unique()) == {0, 1}
    # The categorical feature must carry signal: P(target=1) differs across segments.
    rates = df.groupby("segment")[TARGET].mean()
    assert rates.max() - rates.min() > 0.1


def test_split_is_deterministic_and_stratified():
    df = generate_dataset(n_samples=1000, seed=3)
    Xtr1, Xte1, ytr1, yte1 = split_dataset(df, test_size=0.25, seed=99)
    Xtr2, Xte2, ytr2, yte2 = split_dataset(df, test_size=0.25, seed=99)

    assert list(Xte1.index) == list(Xte2.index)  # same split every time
    assert len(Xte1) == 250
    assert len(Xtr1) + len(Xte1) == len(df)
    # Stratification keeps the positive rate close between train and test.
    assert abs(ytr1.mean() - yte1.mean()) < 0.05


def test_prediction_request_to_frame():
    req = PredictionRequest(
        num_0=0.1, num_1=0.2, num_2=0.3, num_3=0.4, num_4=0.5, num_5=0.6, segment="A"
    )
    frame = req.to_frame()
    assert list(frame.columns) == FEATURES
    assert frame.shape == (1, len(FEATURES))
