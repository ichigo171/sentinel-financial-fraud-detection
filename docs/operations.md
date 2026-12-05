# API, simulation, and deployment notes

## API workflow

`POST /api/v1/transactions/score` validates a timezone-aware transaction event, scores it, and persists the event. An idempotency fingerprint prevents duplicate event IDs from silently accepting different payloads. Scores at or above 60 generate an alert. `GET /api/v1/alerts` lists those alerts; `PATCH /api/v1/alerts/{alert_id}` supports `reviewed`, `confirmed_fraud`, and `false_positive` outcomes. These human review labels are not fed back into model training.

Other useful endpoints:

- `GET /health`: model and database readiness.
- `GET /api/v1/metrics/summary`: scored-event counts and risk-band distribution.
- `GET /api/v1/models/metrics`: held-out model report associated with the loaded bundle.
- `GET /api/v1/profiles/{profile_key}`: available behavior summary for an HMAC-pseudonymized profile key.

The API does not include authentication. Keep it on localhost or a protected private network.

## Transaction simulator

`python -m fraud_detection.simulation` sends reproducible synthetic event batches through the running scoring API. It cycles among synthetic customer profiles, keeps their ordinary spending patterns mostly consistent, and periodically injects an unusual $500–$1,000 `grocery_pos` event. That event shape is intentionally selected to exercise the model's high-risk path on the current research artifact; it is not representative evidence of live fraud. Every transaction is marked `source=simulator`.

The generator is for testing the service path and dashboard only. Synthetic deviations are not ground-truth fraud labels; simulator risk-band counts are not model quality metrics.

## Docker configuration

Compose starts PostgreSQL, then the API (which runs migrations before Uvicorn), and then a static Nginx-served React build. The model bundle stays outside the container image and is mounted read-only from `artifacts/fraud_model.joblib`; this prevents accidental inclusion of a generated binary in source control. The HMAC secret and PostgreSQL password are passed through the ignored local `.env` file.

The checked-in configuration is a local demonstration setup, not hardened infrastructure. Before deployment, add authentication and authorization, TLS, secret management, network restrictions, database backup/restore procedures, container-image scanning, and operational monitoring. Benchmark end-to-end latency and throughput under representative load before making performance claims.
