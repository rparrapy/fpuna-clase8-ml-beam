from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from beam_ml_streaming.features import FEATURE_NAMES, feature_matrix
from beam_ml_streaming.synthetic import generate_events


def train_model(output_dir: Path, *, seed: int = 8, count: int = 6000) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    events = generate_events(count, seed=seed)
    split = int(count * 0.8)
    train, test = events[:split], events[split:]
    x_train, x_test = feature_matrix(train), feature_matrix(test)
    y_train = np.asarray([event["label"] for event in train], dtype=int)
    y_test = np.asarray([event["label"] for event in test], dtype=int)

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed),
            ),
        ]
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    version = f"fraud-logreg-seed{seed}-n{count}"

    reference = {}
    for index, name in enumerate(FEATURE_NAMES):
        edges = np.unique(np.quantile(x_train[:, index], np.linspace(0, 1, 11)))
        if len(edges) < 3:
            edges = np.asarray([x_train[:, index].min() - 1, x_train[:, index].max() + 1])
        counts, _ = np.histogram(x_train[:, index], bins=edges)
        reference[name] = {"edges": edges.tolist(), "counts": counts.tolist()}

    metadata: dict[str, object] = {
        "model_version": version,
        "feature_names": list(FEATURE_NAMES),
        "threshold": 0.5,
        "train_examples": len(train),
        "test_examples": len(test),
        "positive_rate_test": float(y_test.mean()),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "reference_histograms": reference,
    }
    with (output_dir / "model.pkl").open("wb") as model_file:
        pickle.dump(model, model_file)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/model"))
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--count", type=int, default=6000)
    args = parser.parse_args()
    print(json.dumps(train_model(args.output_dir, seed=args.seed, count=args.count), indent=2))


if __name__ == "__main__":
    main()
