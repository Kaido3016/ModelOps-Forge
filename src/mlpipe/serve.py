"""Uvicorn launcher for the FastAPI app (``python -m mlpipe.serve``)."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "mlpipe.api:app",
        host=os.environ.get("MLPIPE_HOST", "0.0.0.0"),
        port=int(os.environ.get("MLPIPE_PORT", "8000")),
        reload=bool(os.environ.get("MLPIPE_RELOAD", "")),
    )


if __name__ == "__main__":
    main()
