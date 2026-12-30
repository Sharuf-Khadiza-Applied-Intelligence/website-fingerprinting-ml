import unittest
import numpy as np
import pandas as pd
from src.data_preprocessing import split_dataset, THREE_FEATURES
from src.evaluation import fit_evaluate
from src.model_optimization import model_suite


class ModelTests(unittest.TestCase):
    def test_model_suite_on_synthetic_data(self):
        rng = np.random.default_rng(9)
        y = pd.Series(np.repeat([1, 2, 3], 20))
        X = pd.DataFrame(rng.normal(size=(len(y), 4)),
                         columns=[*THREE_FEATURES, "extra_feature"])
        X.iloc[0, 0] = np.nan
        X_train, X_test, y_train, y_test = split_dataset(X, y)
        suite = model_suite()
        self.assertEqual(len(suite), 9)
        for name, spec in suite.items():
            with self.subTest(model=name):
                row, fitted = fit_evaluate(name, spec, X_train, X_test,
                                           y_train, y_test)
                self.assertEqual(row["n_test"], len(y_test))
                self.assertTrue(0 <= row["accuracy"] <= 1)
                if spec[1]:
                    self.assertIsNotNone(row["cv_accuracy"])
                if "pca" in fitted.named_steps:
                    self.assertGreaterEqual(
                        fitted.named_steps["pca"].explained_variance_ratio_.sum(),
                        0.99 - 1e-8,
                    )


if __name__ == "__main__":
    unittest.main()
