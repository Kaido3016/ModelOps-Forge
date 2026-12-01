# mlpipe — an end-to-end MLOps pipeline

A compact but **production-grade** reference implementation of the full model
lifecycle — **data → features → train → track → register → serve → monitor** —
built to demonstrate the engineering discipline that separates *shipping models
to production* from *training models in a notebook*.

It runs **entirely offline** (no network, no GPU), trains in seconds on a
reproducible synthetic dataset, and every number in this README was produced by
actually running the code (see [Results](#results-real-run)).

- Author: **Nizar Assad**
- License: MIT
- Stack: scikit-learn · XGBoost (optional) · pydantic · FastAPI · MLflow (optional) · pytest · Docker · GitHub Actions

---

## Why this exists

A model is a tiny part of a production ML system. This repo shows the parts that
usually decide whether a model survives contact with production:

| Concern | How it's addressed here |
| --- | --- |
| Reproducibility | Fixed seeds; dataset persisted to CSV; deterministic split |
| Train/serve skew | Preprocessing lives *inside* the sklearn `Pipeline`, so the exact same transforms run at train and serve time |
| Versioning & rollback | Filesystem model registry with immutable `v1/v2/...` artifacts and a mutable `current` pointer |
| Experiment tracking | MLflow when available, transparent file-based fallback when not |
| Quality gates | Training refuses to register a model below a configurable ROC-AUC |
| Drift detection | PSI-based data-drift monitoring against a captured training baseline |
| Serving | FastAPI with request validation, `/health`, `/model`, `/predict` |
| Confidence to change | 19 pytest tests covering determinism, shapes, metrics, drift, and the API contract |
| Repeatable delivery | Dockerfile (trains at build time), docker-compose, GitHub Actions CI |

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Training (offline / CI)"]
        D["data.py<br/>reproducible dataset<br/>+ request schema"]
        F["features.py<br/>ColumnTransformer"]
        T["train.py<br/>fit Pipeline + evaluate"]
        K["tracking.py<br/>MLflow or file fallback"]
        R["registry.py<br/>versioned artifacts<br/>+ current pointer"]
        D --> F --> T
        T --> K
        T -->|quality gate| R
        T --> B["baseline.json<br/>(for drift)"]
    end

    subgraph Online["Serving (online)"]
        A["api.py — FastAPI<br/>/health /model /predict"]
        R --> A
    end

    subgraph Monitor["Monitoring"]
        M["monitoring.py<br/>PSI drift report"]
        B --> M
        NB["new batch"] --> M
        M -->|drift?| RT["retrain trigger"]
        RT -.-> T
    end
```

---

## Quickstart

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + pytest/ruff/httpx
# optional integrations (auto-detected, not required):
#   pip install -e ".[dev,tracking,boosting]"   # MLflow + XGBoost

# 2. Train -> evaluate -> register (prints real metrics)
python -m mlpipe.train

# 3. Serve the registered model
python -m mlpipe.serve            # http://localhost:8000/docs

# 4. Query it
curl -s localhost:8000/health
curl -s localhost:8000/model
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"num_0":1.5,"num_1":-0.3,"num_2":0.8,"num_3":1.2,"num_4":-1.1,"num_5":0.2,"segment":"A"}'

# 5. See drift detection in action
python -m mlpipe.pipeline drift-demo
```

A `Makefile` wraps the common tasks: `make install | lint | test | train | serve | drift-demo`.

---

## Results (real run)

Produced by `python -m mlpipe.train` on this machine
(**Python 3.14.2, scikit-learn 1.9.0, XGBoost 3.3.0, MLflow 3.14.0**).
Dataset: 4000 rows from `make_classification` (seed 42), stratified 3200/800 split.

```
============================================================
mlpipe training complete
============================================================
estimator        : xgboost.XGBClassifier
tracking backend : mlflow
rows (train/test): 3200/800
------------------------------------------------------------
accuracy  : 0.9487
precision : 0.9579
recall    : 0.9136
f1        : 0.9352
roc_auc   : 0.9859
------------------------------------------------------------
quality gate PASSED (roc_auc >= 0.75)
registered + promoted as: v1
============================================================
```

| metric | value |
| --- | --- |
| accuracy | 0.9487 |
| precision | 0.9579 |
| recall | 0.9136 |
| f1 | 0.9352 |
| roc_auc | 0.9859 |

> These are **honest numbers on a synthetic dataset with a deliberately
> learnable signal** — they prove the pipeline works end to end, not that the
> model would perform this way on real-world data. When XGBoost is not
> installed the pipeline falls back to `sklearn.GradientBoostingClassifier`
> (metrics will differ slightly but remain well above the gate).

### Test suite (real output)

```
19 passed, 1 warning in 13.50s
```

Covering: dataset/split determinism, feature-transform shape and scaling,
training producing a registered model above a sane threshold, PSI drift
flagging an obviously-shifted batch (and *not* flagging a clean one), and the
FastAPI `/health`, `/model`, `/predict` contract via `TestClient`.

---

## The drift-monitoring story

Models rot when the world they see drifts away from the world they were trained
on. `monitoring.py` implements the **Population Stability Index (PSI)** — the
industry-standard, model-agnostic tabular drift metric.

At training time the distribution of each numeric feature is captured to
`models/baseline.json`. Later, any new batch of production traffic can be scored
against that baseline *without labels and without the original training rows*:

```
PSI = Σ (actual% − expected%) · ln(actual% / expected%)
```

with the conventional thresholds:

| PSI | Interpretation | Action |
| --- | --- | --- |
| `< 0.10` | stable | none |
| `0.10 – 0.25` | moderate shift | investigate |
| `≥ 0.25` | significant shift | likely retrain |

`python -m mlpipe.pipeline drift-demo` shifts every numeric feature and prints a
real report — every feature comes back `significant`, `drift_detected: true`,
which is exactly what a monitoring job would alert on and, in the diagram above,
feed back into a retrain trigger.

---

## Design decisions

- **Preprocessing inside the Pipeline.** The `ColumnTransformer` (impute + scale
  + one-hot) is a step of the same `Pipeline` as the model. One `joblib` artifact
  captures everything, so serving can never disagree with training about how a
  feature is encoded.
- **Graceful optional dependencies.** MLflow and XGBoost make the project better
  but are never required. `tracking.py` and `train.py` detect them at runtime and
  fall back to a file-based JSON tracker and `GradientBoostingClassifier`
  respectively — so the repo runs anywhere, which is the whole point of a
  portfolio piece someone else will clone.
- **A registry, not just a pickle.** Versioned immutable directories plus a
  `current` pointer model the two operations that matter in production:
  *ship a new version* and *roll back / promote a specific version*.
- **A quality gate in training.** A model below `min_roc_auc` (default 0.75) is
  never registered — CI fails loudly rather than silently shipping a bad model.
- **Config via environment.** `pydantic-settings` means every path, seed, and
  threshold is overridable with `MLPIPE_*` env vars, no code edits.
- **SQLite MLflow backend.** MLflow 3.x deprecates the plain file store; the code
  uses the recommended `sqlite:///` backend so it works on current and older
  MLflow without opting into a maintenance-mode path.

---

## Project layout

```
mlops-pipeline/
├── pyproject.toml            # src-layout package `mlpipe`, [dev] extras, ruff/pytest config
├── Makefile                  # install / lint / test / train / serve / drift-demo
├── Dockerfile                # multi-stage: trains at build time, ships slim runtime
├── docker-compose.yml        # serve the API on :8000
├── .github/workflows/ci.yml  # install -> ruff -> pytest -> train -> smoke
├── src/mlpipe/
│   ├── config.py             # pydantic-settings configuration
│   ├── data.py               # reproducible dataset + PredictionRequest schema
│   ├── features.py           # ColumnTransformer preprocessing
│   ├── train.py              # fit Pipeline, evaluate, gate, register
│   ├── tracking.py           # MLflow with file-based fallback
│   ├── registry.py           # versioned model registry + current pointer
│   ├── monitoring.py         # PSI drift detection
│   ├── api.py                # FastAPI serving app
│   ├── serve.py              # uvicorn launcher
│   └── pipeline.py           # unified CLI (train | drift-demo | serve)
└── tests/                    # 19 pytest tests (data, features, train, monitoring, api)
```

---

## Testing

```bash
pytest            # or: make test
ruff check .      # or: make lint
```

Tests run training once into an isolated temp workspace (`conftest.py` fixture)
so they never touch your real `models/` directory and stay hermetic.

---

## Docker

```bash
docker compose up --build     # builds, trains at image-build time, serves on :8000
```

The image is multi-stage: the builder installs the package and runs
`python -m mlpipe.train` so the runtime image ships with a registered model and
a baseline already inside it. A `HEALTHCHECK` polls `/health`.

---

## CI

`.github/workflows/ci.yml` runs on push/PR across Python 3.10–3.12:
install → `ruff check` → `pytest` → run training end-to-end → smoke-check that
`mlpipe.api` imports and the model loads. Training runs in CI too, so a
regression that tanks model quality (below the gate) breaks the build.

---

## Honest limitations

- **Synthetic data.** The dataset is `sklearn.make_classification`, not a real
  domain problem. Metrics demonstrate that the machinery works; they say nothing
  about real-world accuracy. This is stated wherever a number appears.
- **Single-node, filesystem-backed.** The registry and (fallback) tracker are
  local directories. A real deployment would use a model registry service and a
  shared tracking server / object store. The abstractions (`registry.py`,
  `tracking.py`) are deliberately shaped so that swap is small.
- **No authentication, rate limiting, or batching** on the API — out of scope for
  a reference pipeline.
- **Drift monitoring is offline/on-demand**, covering numeric features via PSI.
  It is not wired to a scheduler or alerting system, and does not yet cover
  categorical drift or concept (label) drift — natural next steps.
- **No feature store / no online features.** Inputs are self-contained per
  request by design.
- **Environment note:** this repo was verified on Python **3.14** (scikit-learn
  1.9, XGBoost 3.3, MLflow 3.14). The declared floor is 3.10 and CI covers
  3.10–3.12. On the verification machine a system-level `PYTHONPATH` (ROS 2)
  leaked a broken third-party pytest plugin; running in a clean venv (as the
  quickstart does) avoids it. This is a machine quirk, not a repo issue.
