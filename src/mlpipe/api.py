"""FastAPI serving layer.

Endpoints:
    GET  /health   -> liveness + whether a model is loaded
    GET  /model    -> current model version and its evaluation metrics
    POST /predict  -> validated features in, prediction + probability out

The model is loaded lazily from the registry and cached, so the first request
pays the load cost and the process stays stateless-friendly.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException

from . import __version__
from .data import PredictionRequest, PredictionResponse
from .registry import ModelHandle, load_model

app = FastAPI(
    title="mlpipe model API",
    version=__version__,
    description="Serving layer for the mlpipe MLOps pipeline.",
)


@lru_cache(maxsize=1)
def get_model() -> ModelHandle:
    """Load and cache the current registered model."""
    return load_model()


def reset_model_cache() -> None:
    """Clear the cached model (used by tests after (re)training)."""
    get_model.cache_clear()


@app.get("/health")
def health() -> dict:
    try:
        handle = get_model()
        model_loaded, version = True, handle.version
    except Exception:
        model_loaded, version = False, None
    return {"status": "ok", "model_loaded": model_loaded, "model_version": version}


@app.get("/model")
def model_info() -> dict:
    try:
        handle = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"version": handle.version, "metrics": handle.metrics}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        handle = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    frame = request.to_frame()
    try:
        proba = float(handle.pipeline.predict_proba(frame)[0, 1])
        pred = int(proba >= 0.5)
    except Exception as exc:  # malformed feature values that pass schema but break the model
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    return PredictionResponse(
        prediction=pred,
        probability=round(proba, 6),
        model_version=handle.version,
    )
