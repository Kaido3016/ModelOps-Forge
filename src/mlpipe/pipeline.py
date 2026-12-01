"""Unified CLI: ``python -m mlpipe.pipeline <command>``.

Commands:
    train        Run the full train -> evaluate -> register flow.
    drift-demo   Load the training baseline and score an intentionally shifted
                 batch against it, printing the PSI drift report as JSON.
    serve        Launch the FastAPI app with uvicorn.
"""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_train(_args: argparse.Namespace) -> int:
    from . import train

    train.run_training(verbose=True)
    return 0


def _cmd_drift_demo(_args: argparse.Namespace) -> int:
    import pandas as pd

    from .data import NUMERIC_FEATURES, load_dataset
    from .monitoring import compute_baseline, detect_drift, load_baseline

    try:
        baseline = load_baseline()
        source = "trained model baseline"
    except FileNotFoundError:
        baseline = compute_baseline(load_dataset())
        source = "freshly generated dataset (no trained baseline found)"

    df = load_dataset()
    shifted = df.copy()
    for col in NUMERIC_FEATURES:
        shifted[col] = shifted[col] + 4.0  # inject an obvious distribution shift

    report = detect_drift(baseline, pd.DataFrame(shifted))
    print(f"# drift demo (baseline: {source})")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_serve(_args: argparse.Namespace) -> int:
    from . import serve

    serve.main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlpipe", description="mlpipe MLOps CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="Run the full training pipeline")
    sub.add_parser("drift-demo", help="Print a drift report for a shifted batch")
    sub.add_parser("serve", help="Serve the model API")
    return parser


_HANDLERS = {
    "train": _cmd_train,
    "drift-demo": _cmd_drift_demo,
    "serve": _cmd_serve,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _HANDLERS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
