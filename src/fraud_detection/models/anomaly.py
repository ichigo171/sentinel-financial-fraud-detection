from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from fraud_detection.models.evaluation import evaluate_ranking_scores

RANDOM_STATE = 42
ISOLATION_TREES = 200
LOF_SAMPLE_SIZE = 10_000
DBSCAN_SAMPLE_SIZE = 5_000
DBSCAN_MIN_SAMPLES = 10


def _dbscan_eps(training_sample: np.ndarray) -> float:
    neighbor_model = NearestNeighbors(
        n_neighbors=DBSCAN_MIN_SAMPLES,
        n_jobs=4,
    ).fit(training_sample)
    distances = neighbor_model.kneighbors(
        training_sample,
        return_distance=True,
    )[0][:, -1]
    return max(float(np.quantile(distances, 0.9)), 1e-6)


def _explore_dbscan(
    training_matrix: np.ndarray,
    training_labels: np.ndarray,
) -> dict[str, Any]:
    sample_size = min(DBSCAN_SAMPLE_SIZE, len(training_matrix))
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = rng.choice(len(training_matrix), sample_size, replace=False)
    sample = training_matrix[sample_indices]
    labels_for_review = training_labels[sample_indices]

    eps = _dbscan_eps(sample)
    cluster_labels = DBSCAN(
        eps=eps,
        min_samples=DBSCAN_MIN_SAMPLES,
        n_jobs=4,
    ).fit_predict(sample)
    noise = cluster_labels == -1
    cluster_ids = set(cluster_labels.tolist()).difference({-1})
    noise_count = int(noise.sum())
    noise_fraud_count = int(labels_for_review[noise].sum())
    sample_fraud_count = int(labels_for_review.sum())

    return {
        "fit_rows": sample_size,
        "eps": eps,
        "min_samples": DBSCAN_MIN_SAMPLES,
        "cluster_count": len(cluster_ids),
        "noise_fraction": float(noise.mean()),
        "sample_fraud_count": sample_fraud_count,
        "noise_fraud_count": noise_fraud_count,
        "fraud_recall_in_noise": (
            float(noise_fraud_count / sample_fraud_count)
            if sample_fraud_count
            else None
        ),
        "fraud_rate_in_noise": (
            float(noise_fraud_count / noise_count) if noise_count else None
        ),
        "evaluation_note": (
            "Exploratory training-sample clustering only; labels were used for "
            "post-fit enrichment, not for DBSCAN fitting."
        ),
    }


def compare_anomaly_detectors(
    training_matrix: np.ndarray,
    validation_matrix: np.ndarray,
    validation_labels: np.ndarray,
    training_labels_for_dbscan: np.ndarray,
) -> dict[str, Any]:
    """Fit detectors on training features and evaluate validation rankings."""
    if len(training_matrix) != len(training_labels_for_dbscan):
        raise ValueError("DBSCAN review labels must align with training rows")
    if len(validation_matrix) != len(validation_labels):
        raise ValueError("Validation labels must align with validation rows")

    isolation_forest = IsolationForest(
        n_estimators=ISOLATION_TREES,
        max_samples="auto",
        contamination="auto",
        n_jobs=4,
        random_state=RANDOM_STATE,
    )
    isolation_forest.fit(training_matrix)
    isolation_scores = -isolation_forest.score_samples(validation_matrix)

    sample_size = min(LOF_SAMPLE_SIZE, len(training_matrix))
    rng = np.random.default_rng(RANDOM_STATE)
    lof_indices = rng.choice(len(training_matrix), sample_size, replace=False)
    lof = LocalOutlierFactor(
        n_neighbors=min(35, sample_size - 1),
        novelty=True,
        n_jobs=4,
    )
    lof.fit(training_matrix[lof_indices])
    lof_scores = -lof.score_samples(validation_matrix)

    return {
        "isolation_forest": {
            "fit_rows": len(training_matrix),
            "n_estimators": ISOLATION_TREES,
            "ranking_metrics": evaluate_ranking_scores(
                validation_labels,
                isolation_scores,
            ),
        },
        "local_outlier_factor": {
            "fit_rows": sample_size,
            "n_neighbors": min(35, sample_size - 1),
            "ranking_metrics": evaluate_ranking_scores(
                validation_labels,
                lof_scores,
            ),
        },
        "dbscan": _explore_dbscan(
            training_matrix,
            np.asarray(training_labels_for_dbscan),
        ),
    }
