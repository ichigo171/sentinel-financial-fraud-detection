from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RiskScore:
    fraud_probability: float
    risk_score: int
    risk_band: str


def score_risk(fraud_probability: float) -> RiskScore:
    """Map calibrated probability directly to the defined 0-100 risk scale."""
    probability = float(fraud_probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Fraud probability must be finite and in [0, 1]")

    risk_score = min(100, max(0, int(probability * 100)))
    if risk_score < 30:
        risk_band = "low"
    elif risk_score < 60:
        risk_band = "medium"
    elif risk_score < 80:
        risk_band = "high"
    else:
        risk_band = "critical"
    return RiskScore(
        fraud_probability=probability,
        risk_score=risk_score,
        risk_band=risk_band,
    )
