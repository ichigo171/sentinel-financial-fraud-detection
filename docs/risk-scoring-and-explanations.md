# Risk scoring and explanation design

## Risk score

The serving model is a Random Forest trained on the earlier chronological portion of the training data. A sigmoid (Platt) calibrator is fitted only on the later 20% of that training split. The separately supplied chronological test split is reserved for final evaluation. The model uses `amount_log1p`, cyclic hour and weekday features, and merchant category; it excludes direct identity, address/location, age/gender, and the suspicious `fraud_merchant_pct` feature.

The probability is mapped to the requested 0–100 score as `floor(100 × calibrated_probability)`, bounded to `[0,100]`. Bands are low 0–29, medium 30–59, high 60–79, and critical 80–100. The API creates a review alert at score 60 or above. This is a transparent monotonic scale, not a separately optimized operational threshold or proof of a real-world probability.

Anomaly and behavioral signals are intentionally returned separately. Isolation Forest scores are converted to percentile ranks against the training reference distribution. Behavioral deviation is a maximum of its profile-specific component scores and remains an uncalibrated contextual index. Neither is added to the supervised probability: there is no validated common scale or outcome-based weighting that would justify such a blend.

## Holdout results

The current report records ROC-AUC 0.9814, average precision 0.7812, Brier score 0.001584, and log loss 0.00817 on 555,719 records from the supplied synthetic test split. At the high-or-above cutoff, precision was 0.815, recall 0.673, and false-positive rate 0.000591 (1,771 predicted alerts). At the critical cutoff, precision was 0.869 and recall 0.623 (1,539 predicted alerts).

These are dataset-specific offline results. Class prevalence is low, so the overall Brier score is strongly influenced by the large low-risk population. Calibration bins in the middle score range show predicted probabilities that exceed observed fraud rates. Do not describe the model as generally or perfectly calibrated; recalibrate and revalidate on representative deployment data before using probability values operationally.

The baseline, anomaly, behavior, and final risk reports contain the measured values and their evaluation notes. Baseline threshold-selection metrics are validation-only; selecting the threshold on the same validation partition makes those thresholded results optimistic.

## SHAP

SHAP TreeExplainer returns the top five contributions for the uncalibrated Random Forest positive-class probability. Explanations are generated for model risk scores of at least 30. The response includes the baseline expected value and a note that contributions explain the raw forest output—not the calibrated probability, the combined risk score, or causation.

The dashboard labels positive contributions as increasing and negative contributions as decreasing model output. Behavioral profile deviations are displayed as a separate signal. These explanations are intended to help a human investigate; they do not establish intent or constitute a final fraud decision.
