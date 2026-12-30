"""Training-only PCA and a controlled KNN dimensionality comparison."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .knn import knn_pipeline


def pca_models():
    return {
        "knn_pca_euclidean": (
            knn_pipeline(pca=PCA(n_components=0.99, svd_solver="full")),
            None, None),
        "knn_pca_manhattan": (
            knn_pipeline(metric="manhattan",
                         pca=PCA(n_components=0.99, svd_solver="full")),
            None, None),
    }


def plot_pca(X_train, y_train, output_dir):
    images = Path(output_dir) / "images"
    images.mkdir(parents=True, exist_ok=True)
    values = SimpleImputer(strategy="median").fit_transform(X_train)
    values = StandardScaler().fit_transform(values)
    pca = PCA(n_components=2)
    points = pca.fit_transform(values)
    labels, groups = np.unique(y_train.to_numpy(), return_inverse=True)
    # Color indicates ordered label groups, not individual classes.
    groups = groups // max(1, int(np.ceil(len(labels) / 10)))
    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(points[:, 0], points[:, 1], c=groups, cmap="tab10",
                         s=8, alpha=0.35)
    ax.set(title="Training traces in two PCA dimensions",
           xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    fig.colorbar(scatter, ax=ax, label="Ordered label group (not individual website)")
    fig.tight_layout()
    fig.savefig(images / "pca_scatter.png", dpi=180)
    plt.close(fig)
