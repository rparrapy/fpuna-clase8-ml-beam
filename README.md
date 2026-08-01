# Clase 8 — Machine learning con Apache Beam

Laboratorio autocontenido para entrenar un clasificador de fraude, convertirlo
en un artefacto versionado y ejecutar inferencia mediante `RunInference` de
Apache Beam. Marimo coordina el experimento y permite modificar *feature drift*,
tamaño de lote y ventanas sin editar código.

## Arquitectura

```text
eventos JSON ──> TimestampedValue ──> features numpy ──> RunInference
                                                        │ batching dinámico
                                                        ▼
                         PredictionResult ──> predicciones + métricas por ventana
                                                        │
                                                        ▼
                                         calidad · drift · métricas Beam
```

El pipeline usa DirectRunner para ser reproducible en una laptop. Las mismas
transformaciones pueden enviarse a otro runner compatible; las decisiones de
empaquetado del modelo y dependencias deben adaptarse al entorno de ejecución.

## Ejecutar con Docker

```bash
docker compose up --build
```

Abrir <http://localhost:2721>.

## Ejecutar localmente

Requiere Python 3.12 y [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen
uv run marimo edit notebook.py
```

## Ejecución sin interfaz

```bash
uv run python -m beam_ml_streaming.training --output-dir artifacts/model
uv run python scripts/make_smoke_input.py
uv run python -m beam_ml_streaming.beam_pipeline \
  --input tmp/events.jsonl \
  --output-dir tmp/beam-output \
  --model-dir artifacts/model
```

## Verificación

```bash
uv run pytest
uv run ruff check .
uv run marimo check --strict notebook.py
docker compose config --quiet
make smoke
```

## Componentes

- `synthetic.py`: eventos reproducibles con control de drift;
- `features.py`: contrato compartido entre entrenamiento e inferencia;
- `training.py`: modelo Scikit-learn y metadatos versionados;
- `beam_pipeline.py`: `TimestampedValue`, `RunInference`, batching y ventanas;
- `monitoring.py`: calidad y Population Stability Index;
- `notebook.py`: laboratorio reactivo.

## Alcance

El dataset y el modelo son didácticos. Un despliegue real añadiría una fuente
durable, dead-letter queue, registro de modelos, actualización coordinada,
runner distribuido, labels diferidos y observabilidad operacional.

## Referencias

- [Apache Beam — About Beam ML](https://beam.apache.org/documentation/ml/about-ml/)
- [Apache Beam — RunInference](https://beam.apache.org/releases/pydoc/current/apache_beam.ml.inference.html)
- [Apache Beam — RunInference metrics](https://beam.apache.org/documentation/ml/runinference-metrics/)
