"""Feature transform: fit/transform shape and one-hot expansion."""

from __future__ import annotations

import numpy as np

from mlpipe.data import NUMERIC_FEATURES, SEGMENTS, generate_dataset
from mlpipe.features import build_preprocessor


def test_preprocessor_output_shape():
    df = generate_dataset(n_samples=400, seed=5)
    pre = build_preprocessor()
    out = pre.fit_transform(df)

    out = out.toarray() if hasattr(out, "toarray") else np.asarray(out)
    # 6 numeric columns + one-hot of the segment feature (<= number of segments).
    expected_cols = len(NUMERIC_FEATURES) + len(set(df["segment"]))
    assert out.shape == (400, expected_cols)
    assert out.shape[1] <= len(NUMERIC_FEATURES) + len(SEGMENTS)


def test_numeric_features_are_standardised():
    df = generate_dataset(n_samples=1000, seed=6)
    pre = build_preprocessor()
    out = pre.fit_transform(df)
    out = out.toarray() if hasattr(out, "toarray") else np.asarray(out)

    numeric_block = out[:, : len(NUMERIC_FEATURES)]
    assert np.allclose(numeric_block.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(numeric_block.std(axis=0), 1, atol=1e-6)
