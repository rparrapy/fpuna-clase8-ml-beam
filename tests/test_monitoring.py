from pathlib import Path

from beam_ml_streaming.monitoring import drift_report, population_stability_index
from beam_ml_streaming.synthetic import generate_events
from beam_ml_streaming.training import train_model


def test_psi_is_zero_for_equal_distributions() -> None:
    assert population_stability_index([10, 20, 30], [10, 20, 30]) == 0.0


def test_strong_drift_is_visible(tmp_path: Path) -> None:
    metadata = train_model(tmp_path, count=1000)
    report = drift_report(generate_events(800, seed=13, drift=1.0), metadata)
    assert max(item["psi"] for item in report) >= 0.25
