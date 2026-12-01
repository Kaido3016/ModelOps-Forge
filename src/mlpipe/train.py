"""Training entrypoint: data -> features -> train -> evaluate -> track -> register.

Run it with ``python -m mlpipe.train``. It builds a single sklearn Pipeline
(preprocessing + classifier), evaluates on a held-out stratified test set,
records the run with the tracking backend, and -- only if the model clears the
configured AUC gate -- registers it as a new immutable version and promotes it.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from . import __version__, tracking
from .config import settings
from .data import FEATURES, TARGET, load_dataset, split_dataset
from .features import build_preprocessor
from .monitoring import save_baseline
from .registry import register_model


@dataclass
class ModelSpec:
    name: str
    estimator: Any
    params: dict[str, Any]


def build_estimator() -> ModelSpec:
    """Prefer XGBoost when installed; otherwise a sklearn GradientBoosting model.

    Both are deterministic under a fixed seed, so metrics are reproducible.
    """
    try:
        from xgboost import XGBClassifier

        params = dict(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=settings.random_seed,
            eval_metric="logloss",
            tree_method="hist",
        )
        return ModelSpec("xgboost.XGBClassifier", XGBClassifier(**params), params)
    except Exception:
        from sklearn.ensemble import GradientBoostingClassifier

        params = dict(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.1,
            random_state=settings.random_seed,
        )
        return ModelSpec(
            "sklearn.GradientBoostingClassifier",
            GradientBoostingClassifier(**params),
            params,
        )


def build_pipeline(spec: ModelSpec) -> Pipeline:
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", spec.estimator)])


def evaluate(pipeline: Pipeline, X_test, y_test) -> dict[str, float]:
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }


def _model_card(version: str, spec: ModelSpec, metrics: dict[str, float], n_rows: int) -> str:
    lines = [
        f"# Model Card -- mlpipe {version}",
        "",
        f"- **Created:** {datetime.now(timezone.utc).isoformat()}",
        f"- **mlpipe version:** {__version__}",
        f"- **Estimator:** `{spec.name}`",
        f"- **Python:** {platform.python_version()}",
        f"- **Tracking backend:** {tracking.backend()}",
        "",
        "## Intended use",
        "Binary classification demo on a synthetic tabular dataset "
        "(`sklearn.make_classification`, fixed seed). Portfolio/reference use only.",
        "",
        "## Training data",
        f"- {n_rows} rows, features: {', '.join(FEATURES)}, target: `{TARGET}`.",
        f"- Stratified hold-out split, test_size={settings.test_size}, "
        f"seed={settings.random_seed}.",
        "",
        "## Evaluation (held-out test set)",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        lines.append(f"| {k} | {metrics[k]:.4f} |")
    lines += [
        "",
        "## Hyperparameters",
        "```json",
        json.dumps(spec.params, indent=2, sort_keys=True),
        "```",
        "",
        "## Limitations",
        "- Synthetic data: numbers demonstrate the pipeline, not domain performance.",
        "- No fairness/slice analysis; single global threshold (0.5).",
    ]
    return "\n".join(lines) + "\n"


def run_training(verbose: bool = True) -> dict[str, Any]:
    """Full train/evaluate/track/register flow. Returns a summary dict."""
    settings.ensure_dirs()

    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)

    spec = build_estimator()
    pipeline = build_pipeline(spec)
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)

    meta = {
        "estimator": spec.name,
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "seed": settings.random_seed,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tracking_backend": tracking.backend(),
    }

    with tracking.start_run(run_name=None) as run:
        run.log_params({**spec.params, "estimator": spec.name, "seed": settings.random_seed})
        run.log_metrics(metrics)

    gate_passed = metrics["roc_auc"] >= settings.min_roc_auc
    version = None
    if gate_passed:
        record = {**metrics, **meta}
        card = _model_card("pending", spec, metrics, len(df))
        version = register_model(pipeline, record, card)
        # Rewrite the card now that the version is known, and refresh baseline.
        (settings.models_dir / version / "model_card.md").write_text(
            _model_card(version, spec, metrics, len(df))
        )
        save_baseline(X_train)

    summary = {
        "version": version,
        "gate_passed": gate_passed,
        "min_roc_auc": settings.min_roc_auc,
        "metrics": metrics,
        "meta": meta,
    }

    if verbose:
        _print_summary(summary)
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    m = summary["metrics"]
    print("=" * 60)
    print("mlpipe training complete")
    print("=" * 60)
    print(f"estimator        : {summary['meta']['estimator']}")
    print(f"tracking backend : {summary['meta']['tracking_backend']}")
    print(f"rows (train/test): {summary['meta']['n_train']}/{summary['meta']['n_test']}")
    print("-" * 60)
    print(f"accuracy  : {m['accuracy']:.4f}")
    print(f"precision : {m['precision']:.4f}")
    print(f"recall    : {m['recall']:.4f}")
    print(f"f1        : {m['f1']:.4f}")
    print(f"roc_auc   : {m['roc_auc']:.4f}")
    print("-" * 60)
    if summary["gate_passed"]:
        print(f"quality gate PASSED (roc_auc >= {summary['min_roc_auc']})")
        print(f"registered + promoted as: {summary['version']}")
    else:
        print(f"quality gate FAILED (roc_auc < {summary['min_roc_auc']}); not registered")
    print("=" * 60)


def main() -> None:
    run_training(verbose=True)


if __name__ == "__main__":
    main()
