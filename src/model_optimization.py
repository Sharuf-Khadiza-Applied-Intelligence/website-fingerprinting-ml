"""Assemble the common-split model suite without shared notebook state."""

from .knn import knn_models
from .pca_analysis import pca_models
from .random_forest import random_forest_models
from .svm import svm_models


def model_suite(seed=42):
    return {**random_forest_models(seed), **knn_models(),
            **pca_models(), **svm_models(seed)}
