"""Shared fixtures. Redirects all pipeline I/O into a temp dir for isolation."""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Run training once into an isolated tmp workspace; return the summary.

    Every module reads paths from the shared ``settings`` object, so we point
    it at a throwaway directory before importing/using anything else.
    """
    workdir = tmp_path_factory.mktemp("mlpipe_work")

    from mlpipe.config import settings

    settings.data_dir = workdir / "data"
    settings.models_dir = workdir / "models"
    settings.tracking_dir = workdir / "artifacts" / "tracking"
    settings.n_samples = 2000  # smaller = faster tests, still a real signal
    settings.ensure_dirs()

    from mlpipe import train

    summary = train.run_training(verbose=False)

    # Ensure the API loads the freshly trained model from the temp registry.
    import mlpipe.api as api

    importlib.reload(api)
    return summary
