from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

CATEGORIES = np.asarray(["grocery", "fuel", "electronics", "travel"])


def generate_events(
    count: int,
    *,
    seed: int = 8,
    drift: float = 0.0,
    start: datetime | None = None,
) -> list[dict[str, object]]:
    """Genera eventos etiquetados; drift desplaza monto, distancia y mezcla de comercios."""
    if count < 1:
        raise ValueError("count debe ser positivo")
    if not 0.0 <= drift <= 1.0:
        raise ValueError("drift debe estar entre 0 y 1")

    rng = np.random.default_rng(seed)
    origin = start or datetime(2026, 7, 31, 12, 0, tzinfo=UTC)
    probabilities = np.asarray([0.44, 0.26, 0.20, 0.10])
    shifted = np.asarray([0.22, 0.16, 0.28, 0.34])
    category_p = (1.0 - drift) * probabilities + drift * shifted

    events: list[dict[str, object]] = []
    for index in range(count):
        category = str(rng.choice(CATEGORIES, p=category_p))
        category_risk = {
            "grocery": 0.08,
            "fuel": 0.14,
            "electronics": 0.48,
            "travel": 0.58,
        }[category]
        amount = float(rng.lognormal(mean=3.35 + 0.85 * drift, sigma=0.8))
        distance = float(rng.gamma(shape=1.6, scale=7.0 + 18.0 * drift))
        velocity = int(rng.poisson(lam=1.2 + 2.6 * drift))
        is_foreign = bool(rng.random() < 0.05 + 0.25 * drift)
        is_night = bool(rng.random() < 0.18)
        merchant_risk = float(np.clip(category_risk + rng.normal(0, 0.08), 0, 1))
        logit = (
            -5.0
            + 0.48 * np.log1p(amount)
            + 0.035 * distance
            + 0.42 * velocity
            + 2.5 * merchant_risk
            + 1.25 * is_foreign
            + 0.45 * is_night
        )
        probability = 1.0 / (1.0 + np.exp(-logit))
        label = int(rng.random() < probability)
        event_time = origin + timedelta(milliseconds=index * 350 + int(rng.integers(-120, 121)))
        events.append(
            {
                "event_id": f"tx-{seed}-{index:05d}",
                "event_time": event_time.isoformat().replace("+00:00", "Z"),
                "account_id": f"acct-{int(rng.integers(1, 81)):03d}",
                "merchant_category": category,
                "amount": round(amount, 2),
                "distance_from_home_km": round(distance, 3),
                "velocity_1h": velocity,
                "merchant_risk": round(merchant_risk, 4),
                "is_foreign": is_foreign,
                "is_night": is_night,
                "label": label,
            }
        )
    return events
