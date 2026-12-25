import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from moodify.engine import Recommender
from moodify.advanced import (ADVANCED_FEATURES, ADVANCED_PROFILES, AdvancedRecommender,
                               normalized_weights, weighted_distance)

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo.csv"


class TestAdvanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(DEMO)
        cls.engine = Recommender(cls.raw)
        cls.advanced = AdvancedRecommender(cls.engine, n_clusters=4)

    def test_cluster_assignment(self):
        summary = self.advanced.cluster_summary()
        self.assertEqual(summary["tracks"].sum(), self.engine.report.retained_rows)
        self.assertEqual(len(summary), 4)
        self.assertTrue(summary[ADVANCED_FEATURES].ge(0).all().all())
        self.assertTrue(summary[ADVANCED_FEATURES].le(1).all().all())
        self.assertTrue(self.advanced.catalogue["cluster"].between(1,4).all())

    def test_all_moods_exact_match(self):
        names = {"happy":"Demo Happy A", "sad":"Demo Sad A", "calm":"Demo Calm A", "energetic":"Demo Energetic A"}
        for mood, title in names.items():
            with self.subTest(mood=mood):
                r = self.advanced.recommend(mood, 1)
                self.assertEqual(r.iloc[0]["track_name"], title)
                self.assertAlmostEqual(r.iloc[0]["score"], 0)

    def test_custom_target(self):
        r = self.advanced.recommend("happy", 1, target=ADVANCED_PROFILES["sad"])
        self.assertEqual(r.iloc[0]["track_name"], "Demo Sad A")

    def test_weight_only_acousticness(self):
        r = self.advanced.recommend("happy", 1, target=(.8,.75,.7,.9), weights=(0,0,0,5))
        self.assertEqual(r.iloc[0]["track_name"], "Demo Low")
        self.assertAlmostEqual(r.iloc[0]["score"], 0)

    def test_weight_scale_invariant(self):
        r1 = self.advanced.recommend("happy", 5, weights=(3,3,1,1))
        r2 = self.advanced.recommend("happy", 5, weights=(6,6,2,2))
        self.assertEqual(list(r1.track_id), list(r2.track_id))
        self.assertTrue(np.allclose(r1.score,r2.score))

    def test_cluster_restriction_and_preferences(self):
        groups = self.advanced.nearest_clusters("energetic", limit=1)
        r = self.advanced.recommend("energetic", 20, cluster_limit=1, min_popularity=60, unique_songs=True)
        self.assertTrue(set(r.cluster).issubset(set(groups)))
        self.assertTrue(r.popularity.ge(60).all())
        self.assertTrue(r.score.is_monotonic_increasing)

    def test_validation_and_missing_extra_features(self):
        for weights in ((0,0,0,0),(-1,1,1,1),(1,2), (1,np.inf,1,1)):
            with self.assertRaises(ValueError):
                self.advanced.recommend("happy", weights=weights)
        with self.assertRaises(ValueError):
            self.advanced.recommend("happy",target=(.4,.5,1.1,.4))
        with self.assertRaises(ValueError):
            self.advanced.recommend("happy",cluster_limit=99)
        with self.assertRaises(ValueError):
            AdvancedRecommender(Recommender(self.raw.drop(columns=["danceability"])))
        bad = self.raw.copy()
        bad.loc[0,"danceability"] = np.inf
        engine = Recommender(bad)
        self.assertEqual(engine.report.retained_rows,self.engine.report.retained_rows)
        self.assertEqual(AdvancedRecommender(engine).excluded_count,1)

    def test_comparison_uses_same_metric(self):
        report = self.advanced.compare("happy",3)
        self.assertEqual(len(report),3)
        self.assertEqual(report.iloc[0]["candidate_scope"], report.iloc[1]["candidate_scope"])
        self.assertLessEqual(report.iloc[1]["mean_weighted_distance"],
                             report.iloc[0]["mean_weighted_distance"] + 1e-10)
        self.assertLessEqual(report.iloc[2]["candidate_scope"],report.iloc[1]["candidate_scope"])
        self.assertEqual(report["returned"].tolist()[:2],[3,3])

    def test_distance_formula(self):
        matrix=np.array([[1.,0.,1.,0.],[0.,0.,0.,0.]])
        np.testing.assert_allclose(weighted_distance(matrix,np.zeros(4),normalized_weights((1,1,1,1))), [np.sqrt(.5),0.])

    def test_reproducible_clusters(self):
        another=AdvancedRecommender(self.engine,n_clusters=4)
        np.testing.assert_array_equal(self.advanced.catalogue.cluster,another.catalogue.cluster)


if __name__ == '__main__':
    unittest.main()
