"""KNN baselines and controlled comparison configurations."""

from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def knn_pipeline(k=3, metric="euclidean", pca=None):
    steps = [("imputer", SimpleImputer(strategy="median")),
             ("scaler", StandardScaler())]
    if pca is not None:
        steps.append(("pca", pca))
    steps.append(("model", KNeighborsClassifier(n_neighbors=k, metric=metric)))
    return Pipeline(steps)


def knn_models():
    return {
        "knn_k3_euclidean": (knn_pipeline(), None, None),
        "knn_k3_manhattan": (knn_pipeline(metric="manhattan"), None, None),
        "knn_tuned": (knn_pipeline(k=5, metric="minkowski"), {
            "model__n_neighbors": [5, 7],
            "model__weights": ["uniform"],
        }, None),
    }
