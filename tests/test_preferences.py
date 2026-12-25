import unittest
import pandas as pd
from moodify.engine import Recommender

class TestPreferences(unittest.TestCase):
    def setUp(self):
        self.engine = Recommender(pd.DataFrame({
            "track_id": ["a","a","b","c","d","e"],
            "track_name": ["Same Song","Same Song","same song","Other","Different","Last"],
            "artists": ["Artist A","Artist A","artist a","Artist A","Artist B","Artist C"],
            "valence": [.8,.8,.8,.79,.77,.7],
            "energy": [.75,.75,.75,.74,.72,.7],
            "track_genre": ["pop","rock","pop","pop","rock","pop"],
            "popularity": [10,10,90,80,70,60]
        }))

    def test_genre_merge_and_filter(self):
        rock = self.engine.recommend("happy", genre="ROCK")
        self.assertEqual(rock["track_id"].tolist(), ["a","d"])
        self.assertEqual(self.engine.report.duplicate_ids_removed, 1)

    def test_popularity_filter(self):
        r = self.engine.recommend("happy", min_popularity=70)
        self.assertEqual(set(r["track_id"]), {"b","c","d"})

    def test_no_repeated_song(self):
        r = self.engine.recommend("happy", unique_songs=True)
        self.assertNotIn("b", r["track_id"].tolist())

    def test_artist_cap(self):
        r = self.engine.recommend("happy", max_per_artist=1)
        self.assertEqual(r["track_id"].tolist(), ["a","d","e"])

    def test_no_matching_genre(self):
        with self.assertRaisesRegex(ValueError, "No tracks match"):
            self.engine.recommend("happy", genre="none")

    def test_invalid_preferences(self):
        for params in ({"min_popularity":101},{"max_per_artist":0}):
            with self.assertRaises(ValueError):
                self.engine.recommend("happy", **params)

if __name__ == "__main__":
    unittest.main()
