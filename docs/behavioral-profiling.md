# Phase 7 — Behavioral profiling

## Objective and design

Build a profile-specific online feature engine that evaluates each transaction
using **only prior transactions from that same profile**, then updates the
profile. The current dataset supplies synthetic card identifiers, not verified
customer identities. Those identifiers are HMAC-SHA256 pseudonymized using a
local key supplied through `BEHAVIOR_PROFILE_HMAC_KEY`; the raw `cc_num` is
dropped before downstream processing. Do not commit the key or place it in a
report.

The engine maintains rolling histories of the latest 200 amounts, hour-of-day
bins, merchant categories, and prior one-hour transaction counts. A profile
with fewer than five prior events is explicitly cold-started; its deviation
score is `null`, not zero. The rolling one-hour event queue is limited to 10,000
events per profile; exceeding that limit fails explicitly rather than
silently truncating the frequency signal.

For scored events, it calculates:

- a two-sided empirical amount-tail deviation;
- hour-of-day rarity within the recent profile history;
- merchant-category rarity within the recent profile history;
- upper-tail deviation for the count of earlier events in the trailing hour.

The reported `behavior_deviation_score` is the maximum component score. This
means “strongest observed deviation,” not a weighted probability. Individual
components remain available for investigation. The index is not calibrated to
fraud likelihood and is not yet suitable for blending with a supervised
probability into a final risk score.

## Implementation

- `src/fraud_detection/data/profile_identity.py` reads only required transaction
  fields plus `cc_num`, HMACs the identifier, then discards the original column.
- `src/fraud_detection/features/behavioral.py` provides prequential scoring,
  history-only observation, bounded summaries, input checks, and cold-start
  handling.
- `scripts/evaluate_behavioral_profiles.py` warms state from the earlier
  training portion and scores the later validation portion; fraud labels are
  passed to ranking metrics only after scores have been generated.
- `tests/unit/test_behavioral_profiles.py` covers pseudonymization, loader
  privacy, cold starts, prior-only behavior, profile isolation, frequency
  windows, bounded summaries, out-of-order events, and invalid inputs.

## Validation results

The held-out chronological validation period contained 259,335 rows, of which
259,240 had enough profile history for a behavioral score (99.9634% coverage).
The 95 cold-start rows are reported but excluded from ranking metrics.

| Metric | Validation result |
|---|---:|
| Fraud prevalence | 0.5931% |
| Validation cold-start rate | 0.0366% |
| Distinct synthetic profiles | 983 |

| Behavioral signal | ROC-AUC | Average precision |
|---|---:|---:|
| Amount deviation | 0.8132 | 0.0518 |
| Hour-of-day rarity | 0.5000 | 0.0062 |
| Category rarity | 0.4908 | 0.0097 |
| One-hour frequency deviation | 0.7202 | 0.0370 |
| Maximum-component index | 0.7326 | 0.0313 |

These are exploratory results on synthetic data. The behavioral signal ranks
above the validation prevalence but substantially below the supervised models'
average precision; it should be retained as contextual evidence, not treated
as an independent fraud classifier or an online blocking rule.

## Verification and limitations

- `python -m pytest -q`: **23 passed**.
- The full 1,296,675-row training split was used for history warmup, with the
  later 259,335 rows used for ranking evaluation.
- The test split was not read.
- A temporary process-local HMAC key was used for this run and cleared after
  completion; no raw profile identifiers or key were written to the report.
- State is currently in memory. Long-running API use will require state expiry,
  persistence, synchronization across workers, and separately reviewed data
  retention controls.
- Synthetic identifiers and generator-created behavior do not demonstrate
  real-customer profiling validity.

Re-run locally with a secret key of at least 32 bytes in the environment:

```powershell
$env:BEHAVIOR_PROFILE_HMAC_KEY = "<locally configured secret>"
.\.venv\Scripts\python.exe scripts\evaluate_behavioral_profiles.py `
  --train-csv "C:\path\to\processed_train.csv"
```

Do not paste a real secret into chat or commit it to source control.
