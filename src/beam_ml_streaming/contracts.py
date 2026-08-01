from __future__ import annotations

from datetime import datetime
from typing import Any

REQUIRED_FIELDS = {
    "event_id",
    "event_time",
    "account_id",
    "merchant_category",
    "amount",
    "distance_from_home_km",
    "velocity_1h",
    "merchant_risk",
    "is_foreign",
    "is_night",
    "label",
}


def validate_event(event: dict[str, Any]) -> dict[str, Any]:
    missing = REQUIRED_FIELDS - event.keys()
    if missing:
        raise ValueError(f"Campos faltantes: {', '.join(sorted(missing))}")
    datetime.fromisoformat(str(event["event_time"]).replace("Z", "+00:00"))
    if not 0.0 <= float(event["merchant_risk"]) <= 1.0:
        raise ValueError("merchant_risk debe estar entre 0 y 1")
    if int(event["label"]) not in (0, 1):
        raise ValueError("label debe ser 0 o 1")
    return event
