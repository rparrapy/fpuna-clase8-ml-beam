from pathlib import Path

from beam_ml_streaming.scoring import LocalScorer
from beam_ml_streaming.synthetic import generate_events
from beam_ml_streaming.training import train_model


def test_training_produces_versioned_model(tmp_path: Path) -> None:
    metadata = train_model(tmp_path, count=800)
    assert (tmp_path / "model.pkl").exists()
    assert metadata["model_version"] == "fraud-logreg-seed8-n800"
    assert 0.5 < metadata["roc_auc"] <= 1.0


def test_scorer_preserves_contract_and_adds_prediction(tmp_path: Path) -> None:
    train_model(tmp_path, count=800)
    scorer = LocalScorer(tmp_path)
    scorer.open()
    event = generate_events(1, seed=91)[0]
    result = scorer.score(event)
    assert result["event_id"] == event["event_id"]
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["prediction"] in (0, 1)
    assert result["model_version"] == "fraud-logreg-seed8-n800"
