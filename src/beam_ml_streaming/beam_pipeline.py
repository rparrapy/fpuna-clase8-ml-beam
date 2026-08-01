from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import apache_beam as beam
import numpy as np
from apache_beam.ml.inference.base import KeyedModelHandler, PredictionResult, RunInference
from apache_beam.ml.inference.sklearn_inference import SklearnModelHandlerNumpy
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.transforms.window import TimestampedValue

from beam_ml_streaming.features import feature_vector


def predict_probabilities(
    model: Any,
    batch: list[np.ndarray],
    inference_args: dict[str, Any] | None = None,
) -> np.ndarray:
    """Función vectorizada que RunInference aplica a cada batch dinámico."""
    del inference_args
    return model.predict_proba(np.stack(batch))[:, 1]


def assign_event_time(event: dict[str, Any]) -> TimestampedValue:
    timestamp = datetime.fromisoformat(event["event_time"].replace("Z", "+00:00")).timestamp()
    return TimestampedValue(event, timestamp)


def to_keyed_features(event: dict[str, Any]) -> tuple[str, np.ndarray]:
    return json.dumps(event, sort_keys=True), feature_vector(event)


def prediction_to_event(value: tuple[str, PredictionResult]) -> dict[str, Any]:
    serialized_event, result = value
    event = json.loads(serialized_event)
    probability = float(np.asarray(result.inference).reshape(-1)[0])
    return {
        **event,
        "record_type": "prediction",
        "fraud_probability": probability,
        "prediction": int(probability >= 0.5),
    }


class WindowMetricCombineFn(beam.CombineFn):
    def create_accumulator(self) -> tuple[int, int, int, int]:
        return 0, 0, 0, 0

    def add_input(
        self, accumulator: tuple[int, int, int, int], event: dict[str, Any]
    ) -> tuple[int, int, int, int]:
        count, alerts, frauds, true_positives = accumulator
        return (
            count + 1,
            alerts + int(event["prediction"]),
            frauds + int(event["label"]),
            true_positives + int(event["prediction"] and event["label"]),
        )

    def merge_accumulators(
        self, accumulators: list[tuple[int, int, int, int]]
    ) -> tuple[int, int, int, int]:
        values = list(accumulators)
        return tuple(sum(item[index] for item in values) for index in range(4))  # type: ignore[return-value]

    def extract_output(self, accumulator: tuple[int, int, int, int]) -> dict[str, int]:
        count, alerts, frauds, true_positives = accumulator
        return {
            "events": count,
            "alerts": alerts,
            "frauds": frauds,
            "true_positives": true_positives,
        }


class AttachWindow(beam.DoFn):
    def process(
        self,
        element: tuple[str, dict[str, int]],
        window: beam.window.BoundedWindow = beam.DoFn.WindowParam,
    ):
        category, metrics = element
        yield {
            "record_type": "window_metric",
            "merchant_category": category,
            "window_start": window.start.to_utc_datetime().isoformat(),
            "window_end": window.end.to_utc_datetime().isoformat(),
            **metrics,
        }


def _json_line(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True)


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    model_dir: Path,
    *,
    window_seconds: int = 10,
    min_batch_size: int = 4,
    max_batch_size: int = 32,
) -> dict[str, Any]:
    events = [json.loads(line) for line in input_path.read_text().splitlines() if line]
    output_dir.mkdir(parents=True, exist_ok=True)
    handler = KeyedModelHandler(
        SklearnModelHandlerNumpy(
            model_uri=str(model_dir / "model.pkl"),
            inference_fn=predict_probabilities,
            min_batch_size=min_batch_size,
            max_batch_size=max_batch_size,
        )
    )

    pipeline = beam.Pipeline(options=PipelineOptions(["--runner=DirectRunner"]))
    timestamped = pipeline | "Create events" >> beam.Create(events) | "Use event time" >> beam.Map(
        assign_event_time
    )
    predictions = (
        timestamped
        | "Build feature vectors" >> beam.Map(to_keyed_features)
        | "RunInference" >> RunInference(handler)
        | "Decode predictions" >> beam.Map(prediction_to_event)
    )
    _ = (
        predictions
        | "Serialize predictions" >> beam.Map(_json_line)
        | "Write predictions"
        >> beam.io.WriteToText(
            str(output_dir / "predictions.jsonl"),
            shard_name_template="",
            append_trailing_newlines=True,
        )
    )
    _ = (
        predictions
        | "Restore event time after inference" >> beam.Map(assign_event_time)
        | "Key by merchant category" >> beam.Map(
            lambda event: (event["merchant_category"], event)
        )
        | "Fixed event-time windows" >> beam.WindowInto(beam.window.FixedWindows(window_seconds))
        | "Aggregate quality signals" >> beam.CombinePerKey(WindowMetricCombineFn())
        | "Attach window bounds" >> beam.ParDo(AttachWindow())
        | "Serialize window metrics" >> beam.Map(_json_line)
        | "Write window metrics"
        >> beam.io.WriteToText(
            str(output_dir / "window-metrics.jsonl"),
            shard_name_template="",
            append_trailing_newlines=True,
        )
    )

    result = pipeline.run()
    result.wait_until_finish()
    queried = result.metrics().query()
    counters = {
        metric.key.metric.name: metric.committed
        for metric in queried.get("counters", [])
        if "inference" in metric.key.metric.name.lower()
    }
    distributions = {
        metric.key.metric.name: {
            "count": metric.committed.count,
            "sum": metric.committed.sum,
            "min": metric.committed.min,
            "max": metric.committed.max,
        }
        for metric in queried.get("distributions", [])
        if "inference" in metric.key.metric.name.lower()
        or "batch" in metric.key.metric.name.lower()
        or "model" in metric.key.metric.name.lower()
    }
    beam_metrics = {"counters": counters, "distributions": distributions}
    (output_dir / "beam-metrics.json").write_text(
        json.dumps(beam_metrics, indent=2, sort_keys=True)
    )
    return beam_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--window-seconds", type=int, default=10)
    parser.add_argument("--min-batch-size", type=int, default=4)
    parser.add_argument("--max-batch-size", type=int, default=32)
    args = parser.parse_args()
    metrics = run_pipeline(
        args.input,
        args.output_dir,
        args.model_dir,
        window_seconds=args.window_seconds,
        min_batch_size=args.min_batch_size,
        max_batch_size=args.max_batch_size,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
