"""Data layer: reproducible synthetic dataset + request schema.

The dataset is generated with ``sklearn.datasets.make_classification`` under a
fixed seed and persisted to CSV, so the exact same rows are used everywhere
(no network, fully reproducible). It contains six numeric features plus one
categorical feature (``segment``) that carries real signal about the target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from .config import settings

NUMERIC_FEATURES: list[str] = [f"num_{i}" for i in range(6)]
CATEGORICAL_FEATURES: list[str] = ["segment"]
FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET: str = "target"
SEGMENTS: list[str] = ["A", "B", "C", "D"]


def generate_dataset(
    n_samples: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Create a reproducible classification dataset with a learnable signal."""
    n_samples = n_samples or settings.n_samples
    seed = settings.random_seed if seed is None else seed

    X, y = make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_clusters_per_class=2,
        weights=[0.6, 0.4],
        flip_y=0.03,
        class_sep=1.1,
        random_state=seed,
    )

    df = pd.DataFrame(X, columns=NUMERIC_FEATURES)
    df[TARGET] = y.astype(int)

    # Build a categorical feature that genuinely correlates with the target:
    # positives skew toward {A, B}, negatives toward {C, D}, with noise.
    rng = np.random.default_rng(seed)
    p_pos = np.array([0.40, 0.30, 0.20, 0.10])
    p_neg = np.array([0.10, 0.20, 0.30, 0.40])
    segment = np.empty(n_samples, dtype=object)
    for i, label in enumerate(y):
        probs = p_pos if label == 1 else p_neg
        segment[i] = rng.choice(SEGMENTS, p=probs)
    df["segment"] = segment

    return df[FEATURES + [TARGET]]


def load_dataset(path: Path | None = None, regenerate: bool = False) -> pd.DataFrame:
    """Load the bundled CSV, generating it on first use."""
    path = path or settings.dataset_path
    if regenerate or not path.exists():
        settings.ensure_dirs()
        df = generate_dataset()
        df.to_csv(path, index=False)
        return df
    return pd.read_csv(path)


def split_dataset(
    df: pd.DataFrame,
    test_size: float | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Deterministic stratified train/test split."""
    test_size = settings.test_size if test_size is None else test_size
    seed = settings.random_seed if seed is None else seed

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


class PredictionRequest(BaseModel):
    """Schema for a single prediction request (validated at the API edge)."""

    num_0: float = Field(..., description="Numeric feature 0")
    num_1: float = Field(..., description="Numeric feature 1")
    num_2: float = Field(..., description="Numeric feature 2")
    num_3: float = Field(..., description="Numeric feature 3")
    num_4: float = Field(..., description="Numeric feature 4")
    num_5: float = Field(..., description="Numeric feature 5")
    segment: str = Field(..., description="Categorical segment: one of A, B, C, D")

    def to_frame(self) -> pd.DataFrame:
        """Convert to a single-row DataFrame with the training column order."""
        return pd.DataFrame([{f: getattr(self, f) for f in FEATURES}])[FEATURES]

    model_config = {
        "json_schema_extra": {
            "example": {
                "num_0": 0.5,
                "num_1": -1.2,
                "num_2": 0.3,
                "num_3": 2.1,
                "num_4": -0.7,
                "num_5": 1.0,
                "segment": "A",
            }
        }
    }


class PredictionResponse(BaseModel):
    """Schema for a prediction response."""

    prediction: int = Field(..., description="Predicted class (0 or 1)")
    probability: float = Field(..., description="Probability of the positive class")
    model_version: str = Field(..., description="Version of the model that served this")
