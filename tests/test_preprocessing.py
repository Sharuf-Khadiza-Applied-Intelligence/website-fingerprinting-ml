import unittest
import pandas as pd
from src.data_preprocessing import prepare_features, split_dataset, THREE_FEATURES, TARGET
from src.evaluation import metrics


class PreprocessingTests(unittest.TestCase):
    def test_raw_sequences_and_constant_omitted(self):
        df = pd.DataFrame({**{c: [1, 2] for c in THREE_FEATURES},
                           TARGET: [1, 2], "First 50 Packets": ["[]", "[]"],
                           "Sample Size": [100, 100]})
        X, y = prepare_features(df)
        self.assertEqual(list(X.columns), THREE_FEATURES)
        self.assertEqual(y.tolist(), [1, 2])

    def test_disjoint_stratified_split(self):
        X = pd.DataFrame({"a": list(range(60))})
        y = pd.Series([i % 3 for i in range(60)])
        train, test, yt, yv = split_dataset(X, y)
        self.assertTrue(set(train.index).isdisjoint(test.index))
        self.assertEqual(set(yt), set(yv))
        self.assertEqual(len(train) + len(test), 60)

    def test_metrics(self):
        result = metrics(pd.Series([1, 2, 2, 1]), [1, 2, 1, 1])
        self.assertEqual(result["n_correct"], 3)
        self.assertAlmostEqual(result["accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
