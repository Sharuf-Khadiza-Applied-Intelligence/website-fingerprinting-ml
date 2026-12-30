"""Descriptive tables and figures. Run as python -m src.exploratory_analysis."""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .data_preprocessing import load_dataset, prepare_features, split_dataset, TARGET


def generate_eda(frame, X_train, output_dir):
    output = Path(output_dir)
    images, results = output / "images", output / "results"
    images.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    frame.describe(include="all").T.to_csv(results / "descriptive_statistics.csv")
    frame.isna().sum().rename("missing_count").to_csv(results / "missing_values.csv")
    frame[TARGET].value_counts().sort_index().rename("trace_count").to_csv(
        results / "class_counts.csv"
    )
    pd.Series({"rows": len(frame), "columns": len(frame.columns),
               "classes": frame[TARGET].nunique()}).to_csv(results / "dataset_summary.csv")

    size, spread = "Average Packet Size (Abs Value)", "Standard Deviation of Total"
    if size in frame and spread in frame:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(frame[size], frame[spread], s=8, alpha=0.2, color="#306b9b")
        ax.set(xlabel=size, ylabel=spread,
               title="Packet size and spread (all traces; descriptive only)")
        fig.tight_layout()
        fig.savefig(images / "size_vs_spread.png", dpi=180)
        plt.close(fig)

    features = list(X_train.columns[:4])
    values = SimpleImputer(strategy="median").fit_transform(X_train[features])
    scaled = StandardScaler().fit_transform(values)
    fig, axes = plt.subplots(2, len(features), figsize=(3.4 * len(features), 6),
                             squeeze=False)
    for i, name in enumerate(features):
        axes[0, i].hist(values[:, i], bins=30, color="#306b9b")
        axes[0, i].set_title(name, fontsize=9, wrap=True)
        axes[1, i].hist(scaled[:, i], bins=30, color="#c35a4b")
        axes[1, i].set_xlabel("Standardized value")
    axes[0, 0].set_ylabel("Original count")
    axes[1, 0].set_ylabel("Scaled count")
    fig.suptitle("Training feature distributions before and after scaling")
    fig.tight_layout()
    fig.savefig(images / "feature_distributions.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = load_dataset(args.data)
    X, y = prepare_features(frame)
    X_train, _, _, _ = split_dataset(X, y, seed=args.seed)
    generate_eda(frame, X_train, args.output)


if __name__ == "__main__":
    main()
