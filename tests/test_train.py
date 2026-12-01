"""Training + registry: a model is produced, registered, and clears a sane bar."""

from __future__ import annotations

import json

from mlpipe.registry import load_model


def test_training_produces_registered_model(trained):
    assert trained["gate_passed"] is True
    assert trained["version"] == "v1"


def test_metrics_above_sane_threshold(trained):
    m = trained["metrics"]
    # Real learnable signal -> these must be comfortably better than chance.
    assert m["roc_auc"] >= 0.80
    assert m["accuracy"] >= 0.75
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= m[key] <= 1.0


def test_registry_persists_artifacts(trained):
    handle = load_model()  # current pointer -> v1
    assert handle.version == "v1"
    assert (handle.path / "model.joblib").exists()
    assert (handle.path / "metrics.json").exists()
    assert (handle.path / "model_card.md").exists()

    metrics = json.loads((handle.path / "metrics.json").read_text())
    assert metrics["roc_auc"] == trained["metrics"]["roc_auc"]


def test_loaded_model_can_predict(trained):
    from mlpipe.data import FEATURES, generate_dataset

    handle = load_model()
    sample = generate_dataset(n_samples=5, seed=123)[FEATURES]
    preds = handle.pipeline.predict(sample)
    assert len(preds) == 5
    assert set(preds).issubset({0, 1})
