from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import precision_score, recall_score

from beam_ml_streaming.features import FEATURE_NAMES, feature_matrix


def population_stability_index(expected_counts: list[int], actual_counts: list[int]) -> float:
    expected = np.asarray(expected_counts, dtype=float) + 1e-6
    actual = np.asarray(actual_counts, dtype=float) + 1e-6
    expected /= expected.sum()
    actual /= actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(events: list[dict[str, Any]], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    matrix = feature_matrix(events)
    report = []
    for index, name in enumerate(FEATURE_NAMES):
        reference = metadata["reference_histograms"][name]
        edges = np.asarray(reference["edges"], dtype=float)
        actual, _ = np.histogram(matrix[:, index], bins=edges)
        psi = population_stability_index(reference["counts"], actual.tolist())
        report.append(
            {
                "feature": name,
                "psi": psi,
                "estado": "alto" if psi >= 0.25 else "vigilar" if psi >= 0.1 else "estable",
            }
        )
    return report


def quality_summary(predictions: list[dict[str, Any]]) -> dict[str, float]:
    labels = np.asarray([row["label"] for row in predictions], dtype=int)
    predicted = np.asarray([row["prediction"] for row in predictions], dtype=int)
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "alert_rate": float(predicted.mean()),
        "fraud_rate": float(labels.mean()),
    }
