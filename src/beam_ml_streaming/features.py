from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

FEATURE_NAMES = (
    "amount_log",
    "distance_from_home_km",
    "velocity_1h",
    "merchant_risk",
    "is_foreign",
    "is_night",
)


def feature_vector(event: Mapping[str, Any]) -> np.ndarray:
    """Transforma un contrato de evento en el vector usado al entrenar e inferir."""
    amount = max(float(event["amount"]), 0.0)
    return np.asarray(
        [
            np.log1p(amount),
            float(event["distance_from_home_km"]),
            float(event["velocity_1h"]),
            float(event["merchant_risk"]),
            float(bool(event["is_foreign"])),
            float(bool(event["is_night"])),
        ],
        dtype=float,
    )


def feature_matrix(events: list[Mapping[str, Any]]) -> np.ndarray:
    if not events:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    return np.vstack([feature_vector(event) for event in events])
