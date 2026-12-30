"""Run reproducible experiments and write fresh, explicitly labeled outputs.

Run from the repository root:
    python -m src.model_comparison --data data/control.csv
"""

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from .data_preprocessing import load_dataset, prepare_features, split_dataset
from .evaluation import fit_evaluate
from .exploratory_analysis import generate_eda
from .model_optimization import model_suite
from .pca_analysis import plot_pca


def run(data, output="outputs", seed=42, jobs=1, test_size=0.2):
    output = Path(output)
    images, results = output / "images", output / "results"
    images.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(data)
    X, y = prepare_features(frame)
    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=test_size, seed=seed
    )
    generate_eda(frame, X_train, output)
    plot_pca(X_train, y_train, output)
    rows = []
    for name, spec in model_suite(seed).items():
        print(f"Running {name}", flush=True)
        row, model = fit_evaluate(
            name, spec, X_train, X_test, y_train, y_test, seed=seed, jobs=jobs
        )
        if "pca" in model.named_steps:
            pca = model.named_steps["pca"]
            row["pca_components"] = int(pca.n_components_)
            row["pca_retained_variance"] = float(pca.explained_variance_ratio_.sum())
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(results / "model_performance.csv", index=False)
    eligible = [row for row in rows if row["cv_accuracy"] is not None]
    # Pick among the tuned families using training CV, never holdout accuracy.
    best = max(eligible, key=lambda row: row["cv_accuracy"])
    manifest = {
        "status": "fresh run on user-supplied dataset",
        "seed": seed, "test_size": test_size, "cv_folds": 3,
        "train_n": len(y_train), "test_n": len(y_test),
        "n_classes": int(y.nunique()), "n_features": X.shape[1],
        "feature_names": list(X.columns),
        "uniform_random_baseline": 1 / y.nunique(),
        "selected_by_training_cv": best["model"],
        "selected_model_cv_accuracy": best["cv_accuracy"],
        "selected_model_test_accuracy": best["accuracy"],
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
    }
    (results / "run_metadata.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    ordered = table.sort_values("accuracy")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(ordered["model"], ordered["accuracy"], color="#306b9b")
    ax.set(xlim=(0, 1), xlabel="Held-out accuracy",
           title="Fresh experiment: common stratified holdout")
    for i, value in enumerate(ordered["accuracy"]):
        ax.text(min(value + 0.01, 0.95), i, f"{value:.1%}", va="center",
                fontsize=9)
    fig.tight_layout()
    fig.savefig(images / "model_comparison.png", dpi=180)
    plt.close(fig)
    print(table.to_string(index=False))
    print("Selected by training CV:", best["model"])
    return table, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Authorized input CSV")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1,
                        help="Parallel GridSearchCV workers; -1 uses all CPUs")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    run(args.data, args.output, args.seed, args.jobs, args.test_size)


if __name__ == "__main__":
    main()
