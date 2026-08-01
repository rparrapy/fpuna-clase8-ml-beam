.PHONY: setup notebook test lint smoke clean

setup:
	uv sync --frozen

notebook:
	uv run marimo edit notebook.py

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run marimo check --strict notebook.py

smoke:
	uv run python -m beam_ml_streaming.training --output-dir artifacts/model --count 1200
	uv run python scripts/make_smoke_input.py
	uv run python -m beam_ml_streaming.beam_pipeline --input tmp/events.jsonl --output-dir tmp/beam-output --model-dir artifacts/model --window-seconds 5
	uv run python scripts/check_smoke_output.py

clean:
	rm -f artifacts/model/model.pkl artifacts/model/metadata.json tmp/events.jsonl
	rm -rf tmp/beam-output
