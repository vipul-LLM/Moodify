import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from moodify.engine import METHODS, MOOD_PROFILES, Recommender, clean_catalogue

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo.csv"


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.raw = pd.read_csv(DEMO)
        self.engine = Recommender(self.raw)

    def test_cleaning_audit(self):
        self.assertEqual(self.engine.report.to_dict(), {
            "input_rows": 13, "invalid_rows_removed": 1,
            "duplicate_ids_removed": 1, "retained_rows": 11
        })
        self.assertTrue(self.engine.catalogue["track_id"].is_unique)
        self.assertEqual(len(self.raw), 13)

    def test_exact_mood_matches(self):
        expected = {"happy": "demo01", "sad": "demo03", "calm": "demo05", "energetic": "demo07"}
        for mood, track_id in expected.items():
            with self.subTest(mood=mood):
                result = self.engine.recommend(mood, 1)
                self.assertEqual(result.iloc[0]["track_id"], track_id)
                self.assertAlmostEqual(result.iloc[0]["score"], 0.0)

    def test_all_methods_sort_in_correct_direction(self):
        for method in METHODS:
            for mood in MOOD_PROFILES:
                with self.subTest(method=method, mood=mood):
                    result = self.engine.recommend(mood, 5, method)
                    self.assertEqual(len(result), 5)
                    self.assertTrue(result["track_id"].is_unique)
                    self.assertTrue(np.isfinite(result["score"]).all())
                    self.assertTrue(result["score"].is_monotonic_increasing if method.endswith("euclidean")
                                    else result["score"].is_monotonic_decreasing)

    def test_input_validation(self):
        for k in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                self.engine.recommend("happy", k)
        with self.assertRaises(ValueError):
            self.engine.recommend("unknown")
        with self.assertRaises(ValueError):
            self.engine.recommend("happy", method="unknown")

    def test_large_k_and_zero_norm_tracks(self):
        self.assertEqual(len(self.engine.recommend("happy", 99)), 11)
        result = self.engine.recommend("happy", 99, "minmax_cosine")
        self.assertNotIn("demo10", result["track_id"].tolist())
        self.assertEqual(len(result), 10)

    def test_missing_columns_and_invalid_catalogue(self):
        with self.assertRaises(ValueError):
            clean_catalogue(self.raw.drop(columns="energy"))
        with self.assertRaises(ValueError):
            clean_catalogue(self.raw.assign(energy=np.nan))

    def test_bad_metadata_and_nonfinite_features(self):
        data = self.raw.iloc[:3].copy()
        data.loc[data.index[0], "track_name"] = "  "
        data.loc[data.index[1], "energy"] = np.inf
        clean, report = clean_catalogue(data)
        self.assertEqual(len(clean), 1)
        self.assertEqual(report.invalid_rows_removed, 2)

    def test_comparison_results(self):
        comparison = self.engine.compare("happy", 5)
        self.assertEqual(set(comparison["method"]), set(METHODS))
        self.assertEqual(comparison.loc[comparison["method"] == "raw_euclidean", "jaccard_vs_raw"].iloc[0], 1.0)

    def test_zero_norm_cosine_target(self):
        fixture = pd.DataFrame({
            "track_id": ["a", "b"], "track_name": ["A", "B"],
            "artists": ["a", "b"], "valence": [.8, 1.0], "energy": [.75, 1.0]
        })
        with self.assertRaisesRegex(ValueError, "zero-norm"):
            Recommender(fixture).recommend("happy", method="minmax_cosine")

    def test_ties_ordered_by_id(self):
        fixture = pd.DataFrame({
            "track_id": ["b", "a"], "track_name": ["B", "A"],
            "artists": ["b", "a"], "valence": [.8, .8], "energy": [.75, .75]
        })
        self.assertEqual(Recommender(fixture).recommend("happy")["track_id"].tolist(), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
