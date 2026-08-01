import json
from pathlib import Path

from beam_ml_streaming.beam_pipeline import run_pipeline
from beam_ml_streaming.synthetic import generate_events
from beam_ml_streaming.training import train_model


def test_run_inference_pipeline_emits_predictions_and_windows(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "output"
    input_path = tmp_path / "events.jsonl"
    train_model(model_dir, count=800)
    input_path.write_text(
        "\n".join(json.dumps(event) for event in generate_events(40, seed=80)) + "\n"
    )

    run_pipeline(input_path, output_dir, model_dir, window_seconds=5, max_batch_size=8)

    predictions = (output_dir / "predictions.jsonl").read_text().splitlines()
    windows = (output_dir / "window-metrics.jsonl").read_text().splitlines()
    assert len(predictions) == 40
    assert windows
    assert all(json.loads(line)["record_type"] == "prediction" for line in predictions)
