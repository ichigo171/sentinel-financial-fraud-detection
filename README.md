# Sentinel Financial Fraud Monitoring

A research portfolio system for transaction risk scoring, anomaly detection, customer behavior profiling, model explanations, and fraud-alert review. It combines a calibrated supervised model with separate contextual anomaly and behavior signals. It is an educational prototype, not a payment authorization service, production fraud control, or AML compliance system.

## What is implemented

- Chronological dataset exploration and feature engineering, with a feature allowlist designed to avoid known leakage fields.
- Supervised baseline comparison and anomaly-detection experiments.
- Customer-level prequential behavior features with HMAC-pseudonymized profile keys.
- Calibrated Random Forest fraud probabilities, separate Isolation Forest anomaly percentiles, and SHAP feature explanations.
- FastAPI scoring, transaction, alert-review, profile, health, and model-metric endpoints with SQLAlchemy persistence and Alembic migrations.
- React monitoring dashboard and a seeded transaction simulator that sends synthetic events through the API.
- Docker Compose configuration for PostgreSQL, API, and dashboard.

## Data and results caveats

The available local CSVs were identified as processed derivatives of the Sparkov synthetic Kaggle credit-card dataset. Their exact preprocessing lineage is unknown. No source dataset or private identifiers are included here. The reported model metrics are from a chronological holdout of those synthetic records and are not estimates of real-world fraud performance.

The final model report is `reports/risk_model_metrics.json` and the model bundle is `artifacts/fraud_model.joblib`. Both are generated locally and excluded from version control. To reproduce them, obtain the source files separately and run the training command below. Do not copy raw data into the repository.

## Local setup (PowerShell)

Requirements: Python 3.11, Node.js 24 (or compatible current LTS), and npm.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Push-Location frontend
npm ci
Pop-Location
```

Train the persisted model using your local processed files:

```powershell
.\.venv\Scripts\python.exe scripts\train_risk_model.py `
  --train-csv "C:\path\to\processed_train.csv" `
  --test-csv "C:\path\to\processed_test.csv"
```

Set local runtime configuration in the PowerShell session. Use a randomly generated secret with at least 32 bytes; do not commit it:

```powershell
$env:DATABASE_URL = "sqlite:///./fraud_monitor.db"
$env:BEHAVIOR_PROFILE_HMAC_KEY = "<at-least-32-random-bytes>"
$env:MODEL_BUNDLE_PATH = "artifacts/fraud_model.joblib"
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn fraud_detection.api.main:app --app-dir src --reload
```

In another terminal:

```powershell
Push-Location frontend
$env:VITE_API_BASE_URL = "http://localhost:8000"
npm run dev
Pop-Location
```

The dashboard is at `http://localhost:5173`, API docs at `http://localhost:8000/docs`, and readiness at `http://localhost:8000/health`. The API refuses readiness when its model or database is unavailable.

Send a deterministic batch of synthetic transactions after the API is healthy:

```powershell
.\.venv\Scripts\python.exe -m fraud_detection.simulation --count 50 --profiles 8 --seed 42
```

The simulator creates synthetic profile IDs, ordinary and deliberately unusual transactions, and labels every event with `source=simulator`. It does not create ground-truth fraud labels or measure detector accuracy.

## Docker Compose

Docker Desktop (or another Docker Engine) must be running. First train or otherwise provide the local model bundle. Copy `.env.example` to `.env`, replace both placeholders with random values, then:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The API will run Alembic migrations on startup. PostgreSQL data persists in the `postgres_data` named volume; the model bundle is mounted read-only from `artifacts`. Open the dashboard at `http://localhost:8080`. Stop the services with `docker compose down`; `docker compose down -v` also removes the database volume.

Do not expose these unauthenticated research endpoints to the public internet. The HMAC key is required and must be kept stable to preserve profile pseudonyms. Replacing it breaks continuity for previously accumulated behavior history.

## Evaluation and development

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Push-Location frontend
npm run build
Pop-Location
```

Model and feature details, dataset caveats, metrics, and limitations are in [`docs/`](docs/). Metrics emphasize PR-AUC, precision, recall, calibration, and false-positive tradeoffs rather than accuracy alone.

## Current limitations

- The API and profile history are intended for a single local research instance; behavior state is process-local and not shared across API workers.
- The dashboard presents high-risk counts and historical metrics, not confirmed live fraud outcomes. Alerts need human review.
- There is no authentication/authorization, payment-network integration, audited model governance, formal AML investigation workflow, or production load benchmark.
- PostgreSQL and Docker deployment configuration is provided, but container execution must be verified on a machine with a running Docker Engine.
- Drift monitoring, online retraining, graph analysis, and deep learning remain out of scope until they can be validated against suitable data.
