import marimo

__generated_with = "0.23.16"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import subprocess
    import sys
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import pandas as pd

    from beam_ml_streaming.monitoring import drift_report, quality_summary
    from beam_ml_streaming.synthetic import generate_events
    from beam_ml_streaming.training import train_model

    project_dir = Path(__file__).resolve().parent
    model_dir = project_dir / "artifacts/model"
    tmp_dir = project_dir / "tmp"
    output_dir = tmp_dir / "beam-output"
    tmp_dir.mkdir(exist_ok=True)
    return (
        alt,
        drift_report,
        generate_events,
        json,
        mo,
        model_dir,
        output_dir,
        pd,
        project_dir,
        quality_summary,
        subprocess,
        sys,
        tmp_dir,
        train_model,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Clase 8 · Machine learning con Apache Beam

    **Pregunta guía:** ¿cómo convertimos un modelo offline en una transformación
    distribuible, observable y reproducible sobre datos en movimiento?

    El laboratorio recorre el ciclo completo: eventos → features →
    `RunInference` → `PredictionResult` → calidad por ventanas → drift.
    """)
    return


@app.cell
def _(mo):
    train_button = mo.ui.run_button(label="1 · Entrenar modelo reproducible")
    train_button
    return (train_button,)


@app.cell
def _(model_dir, mo, train_button, train_model):
    if train_button.value or not (model_dir / "model.pkl").exists():
        training_metadata = train_model(model_dir, seed=8, count=6000)
    else:
        import json as _json

        training_metadata = _json.loads((model_dir / "metadata.json").read_text())
    mo.vstack(
        [
            mo.md("## 1. Artefacto offline"),
            mo.ui.table(
                [
                    {"métrica": "Versión", "valor": training_metadata["model_version"]},
                    {"métrica": "ROC AUC", "valor": f"{training_metadata['roc_auc']:.3f}"},
                    {
                        "métrica": "Average precision",
                        "valor": f"{training_metadata['average_precision']:.3f}",
                    },
                    {"métrica": "Features", "valor": len(training_metadata["feature_names"])},
                ],
                selection=None,
            ),
        ]
    )
    return (training_metadata,)


@app.cell
def _(mo):
    event_count = mo.ui.slider(100, 1500, value=500, step=100, label="Eventos")
    drift_level = mo.ui.slider(0.0, 1.0, value=0.0, step=0.1, label="Drift")
    max_batch_size = mo.ui.dropdown(
        options={"8": 8, "16": 16, "32": 32, "64": 64},
        value="32",
        label="Batch máximo",
    )
    window_seconds = mo.ui.dropdown(
        options={"5 s": 5, "10 s": 10, "20 s": 20},
        value="10 s",
        label="Ventana de event time",
    )
    mo.vstack(
        [
            mo.md("## 2. Configurar el experimento"),
            mo.hstack(
                [event_count, drift_level, max_batch_size, window_seconds], widths="equal"
            ),
        ]
    )
    return drift_level, event_count, max_batch_size, window_seconds


@app.cell
def _(drift_level, event_count, generate_events, pd):
    stream_events = generate_events(event_count.value, seed=42, drift=float(drift_level.value))
    stream_frame = pd.DataFrame(stream_events)
    return stream_events, stream_frame


@app.cell
def _(alt, mo, stream_frame):
    amount_chart = (
        alt.Chart(stream_frame)
        .mark_bar(color="#2563EB")
        .encode(
            x=alt.X("amount:Q", bin=alt.Bin(maxbins=35), title="Monto"),
            y=alt.Y("count():Q", title="Eventos"),
        )
        .properties(height=250)
    )
    category_chart = (
        alt.Chart(stream_frame)
        .mark_bar(color="#0F766E")
        .encode(
            x=alt.X("merchant_category:N", title="Categoría"),
            y=alt.Y("count():Q", title="Eventos"),
        )
        .properties(height=250)
    )
    mo.hstack([mo.ui.altair_chart(amount_chart), mo.ui.altair_chart(category_chart)])
    return


@app.cell
def _(drift_report, mo, stream_events, training_metadata):
    current_drift = drift_report(stream_events, training_metadata)
    mo.vstack(
        [
            mo.md("### PSI contra el conjunto de entrenamiento"),
            mo.ui.table(current_drift, selection=None),
            mo.md("`PSI < 0.10`: estable · `0.10–0.25`: vigilar · `≥ 0.25`: alto"),
        ]
    )
    return


@app.cell
def _(mo):
    run_beam = mo.ui.run_button(label="3 · Ejecutar Beam RunInference")
    run_beam
    return (run_beam,)


@app.cell
def _(
    json,
    max_batch_size,
    model_dir,
    output_dir,
    project_dir,
    run_beam,
    stream_events,
    subprocess,
    sys,
    tmp_dir,
    window_seconds,
):
    input_path = tmp_dir / "events.jsonl"
    input_path.write_text("\n".join(json.dumps(row) for row in stream_events) + "\n")
    beam_log = "Presiona el botón para ejecutar el pipeline con DirectRunner."
    if run_beam.value:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "beam_ml_streaming.beam_pipeline",
                "--input",
                str(input_path),
                "--output-dir",
                str(output_dir),
                "--model-dir",
                str(model_dir),
                "--window-seconds",
                str(window_seconds.value),
                "--max-batch-size",
                str(max_batch_size.value),
            ],
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        beam_log = completed.stdout + completed.stderr
    predictions = []
    window_metrics = []
    beam_metrics = {}
    predictions_path = output_dir / "predictions.jsonl"
    windows_path = output_dir / "window-metrics.jsonl"
    metrics_path = output_dir / "beam-metrics.json"
    if predictions_path.exists():
        predictions = [json.loads(line) for line in predictions_path.read_text().splitlines()]
    if windows_path.exists():
        window_metrics = [json.loads(line) for line in windows_path.read_text().splitlines()]
    if metrics_path.exists():
        beam_metrics = json.loads(metrics_path.read_text())
    return beam_log, beam_metrics, predictions, window_metrics


@app.cell
def _(beam_log, beam_metrics, mo, predictions, quality_summary, window_metrics):
    if predictions:
        summary = quality_summary(predictions)
        result_view = mo.vstack(
            [
                mo.md("## 3. Resultado del pipeline"),
                mo.hstack(
                    [
                        mo.stat(str(len(predictions)), label="Predicciones"),
                        mo.stat(f"{summary['precision']:.1%}", label="Precision"),
                        mo.stat(f"{summary['recall']:.1%}", label="Recall"),
                        mo.stat(f"{summary['alert_rate']:.1%}", label="Alertas"),
                    ],
                    widths="equal",
                ),
                mo.md(f"Beam emitió **{len(window_metrics)} agregados de ventana**."),
                mo.ui.table(window_metrics[:20], selection=None),
                mo.md("### Métricas internas de RunInference"),
                mo.json(beam_metrics),
            ]
        )
    else:
        result_view = mo.callout(mo.md(f"```text\n{beam_log[-3000:]}\n```"), kind="neutral")
    result_view
    return


@app.cell
def _(alt, mo, pd, predictions):
    if predictions:
        prediction_frame = pd.DataFrame(predictions)
        probability_chart = (
            alt.Chart(prediction_frame)
            .mark_circle(size=45, opacity=0.55)
            .encode(
                x=alt.X("event_time:T", title="Tiempo de evento"),
                y=alt.Y("fraud_probability:Q", title="P(fraude)"),
                color=alt.Color("merchant_category:N", title="Categoría"),
                tooltip=["event_id", "amount", "fraud_probability", "label", "prediction"],
            )
            .properties(height=320)
        )
        chart_view = mo.ui.altair_chart(probability_chart)
    else:
        chart_view = mo.md("La serie aparecerá después de ejecutar `RunInference`.")
    mo.vstack([mo.md("### Predicciones sobre tiempo de evento"), chart_view])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Decisiones para llevarse

    1. El `ModelHandler` define cómo cargar, agrupar y ejecutar el modelo.
    2. `RunInference` conserva el contrato Beam: recibe y produce `PCollection`.
    3. El batching cambia throughput, latencia y memoria; debe medirse.
    4. Tiempo de evento y ventanas siguen definiendo el significado de las métricas.
    5. Una predicción operable necesita versión, calidad, drift y observabilidad.
    """)
    return


if __name__ == "__main__":
    app.run()
