# Fraud Detection System Architecture

## Status and scope

Phase 2 design specification, updated after Phase 3 dataset inspection. The
working dataset is a user-provided, processed derivative matching the
Sparkov-generated Kaggle Credit Card Transactions Fraud Detection dataset. The
source data is simulated; the exact processing lineage of these local CSVs is
not yet confirmed. This system is for research and demonstration; it does not
make payment, compliance, or customer account decisions.

## Architecture overview

```text
                         OFFLINE TRAINING
 Dataset files -> adapter -> point-in-time features -> temporal evaluation
                                                       |
                     model comparison -> calibration -> versioned bundle
                                                       |
                         ONLINE SCORING               v
 Simulator/API -> validation -> feature builder -> model bundle
      -> supervised probability + anomaly score + behavior score
      -> calibrated risk scorer -> explanations -> PostgreSQL
                                                       |
                                             FastAPI responses/events
                                                       |
                                                React dashboard
```

The first release is a modular monolith. Training and API serving share a
versioned feature contract, but run as separate commands/processes. PostgreSQL
stores application records; model artifacts are files under a local artifacts
directory in development. Dataset files, credentials, and generated artifacts
are excluded from version control.

## Component responsibilities

| Component | Responsibility |
|---|---|
| Dataset adapter | Read the processed train/test CSVs, validate schema and labels, preserve source provenance, and map available fields to a canonical event representation. |
| Feature pipeline | Fit preprocessing only on training partitions; build model features and strictly historical profile features. Record the feature-schema version. |
| Training/evaluation | Run reproducible temporal splits, train candidate models, calibrate probabilities, evaluate thresholds, and package all inference dependencies. |
| Scoring service | Validate a request, load one compatible model bundle, produce component scores, compose the final score, and persist the result. |
| Behavioral profiler | Maintain bounded, time-aware statistics for a proxy profile key; report cold-start and low-history states explicitly. |
| Explainability service | Generate model-specific feature contributions and separate behavioral reason codes; format them as non-causal, user-readable evidence. |
| API | Expose scoring, transaction/alert investigation, model metrics, and health endpoints with typed request/response contracts. |
| Simulator | Generate clearly labeled synthetic events and send them through the same API and scoring path used by dashboard demonstrations. |
| Dashboard | Present operational counts, risk distribution, alerts, transaction detail, profile context, and model evaluation results. |

## Canonical event and feature contract

The dataset adapter and simulator map into a canonical event with:

- `event_id`, `event_time`, `amount`, and `currency`;
- optional `profile_key` (a pseudonymous synthetic-card profile, never treated as a verified real identity);
- optional merchant/category/location fields only when a source actually supplies them;
- source-specific fields in a validated feature payload, with provenance and schema version.

Missing optional fields remain missing; the pipeline must not manufacture location,
merchant, or customer attributes. Store only data needed for this research system.
Do not accept or store payment-card numbers, authentication secrets, or real
customer personal data.

The scoring response contains:

```text
event_id
fraud_probability          # calibrated supervised probability
anomaly_score              # normalized ranking signal, not a probability
behavior_deviation_score   # profile deviation signal, with history status
risk_score                 # validated score in [0, 100]
risk_band                  # low | medium | high | critical
reasons[]                  # feature contributions and behavioral signals
model_version
feature_schema_version
```

## Modeling and risk-score contract

Candidate supervised models are Logistic Regression, Random Forest, and XGBoost.
The first anomaly comparison is Isolation Forest and Local Outlier Factor;
DBSCAN is an offline clustering experiment, not part of the initial online
scoring path.

For the current dataset, derive a profile key from the synthetic card identifier
using a keyed hash; never expose or log the source identifier. The key is for
profile grouping, not a predictive feature. All profile features for an event
use only earlier events. A first-seen or insufficient-history profile returns
an explicit cold-start status instead of a misleading zero-deviation claim.
Exclude `fraud_merchant_pct` from training and scoring until its derivation and
point-in-time availability are verified.

The behavioral module retains a bounded rolling history per profile for amount,
hour-of-day, category, and prior one-hour transaction counts. It reports each
deviation component separately. Its current aggregate is the maximum component
deviation, a transparent but uncalibrated index—not a probability or final
fraud-risk score. Profile state is process-local; persistent storage, profile
expiry, and multi-worker synchronization are later API/database concerns.

Keep the supervised probability, anomaly score, and behavioral score as distinct
signals. Compare the calibrated supervised model alone against a meta-scorer
trained on out-of-fold component predictions. Calibrate and select operating
thresholds on a separate later-in-time validation partition. Use a final
untouched chronological holdout for reporting. If the combined scorer does not
justify its complexity on that holdout, ship the simpler calibrated classifier
score.

The configured risk bands are Low (0-29), Medium (30-59), High (60-79), and
Critical (80-100). Their thresholds are validated against the alert volume and
precision/recall trade-off; they are not claims of universally meaningful risk.
SHAP output must identify the model output and scale it explains. Behavioral
reasons are generated separately and must not be presented as SHAP findings.

## API surface

Initial versioned routes:

| Route | Purpose |
|---|---|
| `POST /api/v1/transactions/score` | Validate, score, persist, and return a transaction result. |
| `GET /api/v1/transactions/{event_id}` | Retrieve a scored transaction and its explanation. |
| `GET /api/v1/alerts` | Filter and page through suspicious transactions. |
| `GET /api/v1/profiles/{profile_key}` | Inspect a proxy profile and its history/cold-start status. |
| `GET /api/v1/metrics/summary` | Return transaction totals, risk counts, and suspicious value. |
| `GET /api/v1/models/metrics` | Return stored evaluation metrics and active model metadata. |
| `GET /health` | Report process and database readiness without exposing secrets. |

Use Pydantic request/response models, explicit validation errors, bounded
pagination, and idempotent event identifiers for simulator retries. This is an
advisory scoring API: it does not block or decline a payment.

## Persistence

Initial PostgreSQL entities:

- `scored_transactions`: event identifier/time, amount, source, component scores,
  final score/band, model and feature versions, and a minimal source-feature
  payload needed for investigation.
- `alerts`: alert status, severity, creation time, and review outcome where
  available.
- `profile_snapshots`: proxy key, as-of time, profile statistics, sample count,
  and profile-feature version.
- `model_runs`: dataset/version metadata, split boundaries, parameters, metrics,
  calibration details, and artifact identifier.

Use migrations for schema changes. Keep model binaries outside database rows.
Retention and access policies must be decided before introducing any real data;
the initial application uses public research data and generated simulator events.

## Repository layout

```text
finance-project/
├── docs/architecture.md
├── configs/
├── data/{raw,interim,processed}/
├── artifacts/
├── notebooks/
├── src/fraud_detection/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── scoring/
│   ├── explainability/
│   ├── api/
│   ├── db/
│   └── simulator/
├── frontend/src/{pages,components,api}/
├── scripts/
└── tests/{unit,integration,fixtures}/
```

Use `pyproject.toml` with a lockfile for Python dependencies, Alembic for
migrations, pytest for tests, and a Node lockfile for the React application.
Docker Compose is the local integration environment. Exact dependency versions
will be recorded when implementation begins.

## Local operation and observability

The initial supported deployment is local Docker Compose: API, PostgreSQL, and
frontend. Model training is a separate command and is not triggered by API
requests. Configuration and database credentials come from environment
variables; `.env` and raw data are ignored by Git.

Structured logs include request/event IDs, model version, outcome, and measured
latency, but not raw feature payloads or secrets. Report local throughput and
latency only after benchmarking on identified hardware. No streaming broker,
GPU, or deep-learning framework is required for the initial tabular system.

## Verification gates

1. **Before baseline models:** establish the available dataset provenance,
   exclude unverified engineered fields, and pass schema and leakage tests.
2. **Before risk-score work:** retain an untouched chronological holdout and
   component-level scores; use a separate validation partition for threshold
   selection.
3. **Before API integration:** test scoring parity between offline and serving
   features, including cold-start profiles and missing optional attributes.
4. **Before dashboard/deployment:** pass API/database integration tests and
   report measured local performance with limitations.
