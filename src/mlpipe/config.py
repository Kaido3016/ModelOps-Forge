"""Centralised configuration.

Uses pydantic-settings so every knob can be overridden via environment
variables (prefix ``MLPIPE_``) without touching code -- the same object is
used by training, serving, and tests.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root = two levels up from this file (src/mlpipe/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for the whole pipeline."""

    model_config = SettingsConfigDict(env_prefix="MLPIPE_", env_file=".env", extra="ignore")

    # Reproducibility
    random_seed: int = 42
    test_size: float = 0.2

    # Synthetic dataset shape (only used when the CSV is (re)generated)
    n_samples: int = 4000

    # Filesystem layout
    data_dir: Path = Field(default=REPO_ROOT / "data")
    models_dir: Path = Field(default=REPO_ROOT / "models")
    tracking_dir: Path = Field(default=REPO_ROOT / "artifacts" / "tracking")

    # Model quality gate: training refuses to register a model below this AUC.
    min_roc_auc: float = 0.75

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / "dataset.csv"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.models_dir, self.tracking_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
