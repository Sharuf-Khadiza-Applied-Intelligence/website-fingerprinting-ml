"""Fit only on training observations and evaluate only on held-out traces."""

import json
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.base import clone


def metrics(y_test, predictions):
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "weighted_precision": precision_score(
            y_test, predictions, average="weighted", zero_division=0),
        "weighted_recall": recall_score(
            y_test, predictions, average="weighted", zero_division=0),
        "weighted_f1": f1_score(
            y_test, predictions, average="weighted", zero_division=0),
        "n_test": len(y_test),
        "n_correct": int((y_test.to_numpy() == predictions).sum()),
    }


def fit_evaluate(name, spec, X_train, X_test, y_train, y_test, *, seed=42,
                 folds=3, jobs=1):
    estimator, grid, features = spec
    if features is not None:
        X_train, X_test = X_train[features], X_test[features]
    if X_train.isna().all().any():
        raise ValueError("A selected predictor is entirely missing in training.")
    estimator = clone(estimator)
    cv_score, best_params = None, {}
    if grid:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        search = GridSearchCV(
            estimator, grid, cv=cv, scoring="accuracy", n_jobs=jobs,
            refit=True, error_score="raise",
        )
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        cv_score = float(search.best_score_)
        best_params = search.best_params_
    else:
        fitted = estimator.fit(X_train, y_train)
    predicted = fitted.predict(X_test)
    row = {"model": name, **metrics(y_test, predicted),
           "cv_accuracy": cv_score,
           "best_params": json.dumps(best_params, sort_keys=True)}
    return row, fitted
