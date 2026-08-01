import json
from pathlib import Path

predictions = [
    json.loads(line)
    for line in Path("tmp/beam-output/predictions.jsonl").read_text().splitlines()
]
metrics = [
    json.loads(line)
    for line in Path("tmp/beam-output/window-metrics.jsonl").read_text().splitlines()
]
assert len(predictions) == 80, f"Se esperaban 80 predicciones, se recibieron {len(predictions)}"
assert metrics, "El job no emitió métricas de ventana"
print({"predictions": len(predictions), "windows": len(metrics)})
