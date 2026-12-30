"""RBF SVM baseline and historical hyperparameter search."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def svm_pipeline(seed=42):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=1, gamma="scale", random_state=seed)),
    ])


def svm_models(seed=42):
    return {
        "svm_default": (svm_pipeline(seed), None, None),
        "svm_tuned": (svm_pipeline(seed), {
            "model__C": [1, 10],
            "model__kernel": ["rbf"],
        }, None),
    }
