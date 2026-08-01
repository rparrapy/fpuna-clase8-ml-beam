import pytest

from beam_ml_streaming.contracts import validate_event
from beam_ml_streaming.synthetic import generate_events


def test_generated_event_satisfies_contract() -> None:
    event = generate_events(1)[0]
    assert validate_event(event) is event


def test_invalid_risk_is_rejected() -> None:
    event = generate_events(1)[0]
    event["merchant_risk"] = 2.0
    with pytest.raises(ValueError, match="merchant_risk"):
        validate_event(event)
