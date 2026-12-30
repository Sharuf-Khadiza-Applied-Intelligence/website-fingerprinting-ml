"""Random Forest configurations derived from the exploratory analysis."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from .data_preprocessing import THREE_FEATURES


def random_forest_models(seed=42):
    def pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(random_state=seed, n_jobs=1)),
        ])
    return {
        "rf_three_features": (pipeline(), None, THREE_FEATURES),
        "rf_tuned": (pipeline(), {
            "model__n_estimators": [50, 100],
            "model__max_depth": [5, 10],
        }, None),
    }
