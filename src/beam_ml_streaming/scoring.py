from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

from beam_ml_streaming.contracts import validate_event
from beam_ml_streaming.features import feature_vector


class LocalScorer:
    """Contrato de inferencia compartido por pruebas y el operador RichMapFunction."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.model: Any | None = None
        self.metadata: dict[str, Any] | None = None

    def open(self) -> None:
        with (self.model_dir / "model.pkl").open("rb") as model_file:
            self.model = pickle.load(model_file)
        self.metadata = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))

    def score(self, event: dict[str, Any]) -> dict[str, Any]:
        validate_event(event)
        if self.model is None or self.metadata is None:
            raise RuntimeError("El modelo debe cargarse con open() antes de inferir")
        started = time.perf_counter_ns()
        probability = float(self.model.predict_proba(feature_vector(event).reshape(1, -1))[0, 1])
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        return {
            **event,
            "record_type": "prediction",
            "fraud_probability": probability,
            "prediction": int(probability >= float(self.metadata["threshold"])),
            "model_version": self.metadata["model_version"],
            "inference_ms": elapsed_ms,
        }
