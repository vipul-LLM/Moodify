import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from moodify.engine import Recommender
from moodify.advanced import ADVANCED_PROFILES, AdvancedRecommender
from moodify.personalization import (adapt_target, dump_library, hidden_tracks, load_library,
                                     new_library, set_feedback, toggle_favorite, MAX_IMPORT_BYTES)

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo.csv"


class TestPersonalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Recommender(pd.read_csv(DEMO))
        cls.advanced = AdvancedRecommender(cls.engine)

    def test_favorite_and_feedback_toggles(self):
        s = new_library()
        toggle_favorite(s,"demo01")
        toggle_favorite(s,"demo01")
        self.assertEqual(s["favorites"],[])
        set_feedback(s,"happy","demo02","like")
        set_feedback(s,"happy","demo02","hide")
        self.assertEqual(hidden_tracks(s,"happy"),{"demo02"})
        self.assertEqual(hidden_tracks(s,"sad"),set())
        set_feedback(s,"happy","demo02","hide")
        self.assertEqual(hidden_tracks(s,"happy"),set())

    def test_hide_excludes_and_refills_in_both_modes(self):
        s = new_library()
        set_feedback(s,"happy","demo01","hide")
        for engine in [self.engine,self.advanced]:
            r=engine.recommend("happy",5,exclude_track_ids=hidden_tracks(s,"happy"))
            self.assertEqual(len(r),5)
            self.assertNotIn("demo01",r.track_id.tolist())

    def test_feedback_pull_and_mood_isolation(self):
        s=new_library()
        set_feedback(s,"happy","demo03","like")
        t=ADVANCED_PROFILES["happy"]
        adapted=adapt_target("happy",t,self.engine.catalogue,s)
        self.assertEqual(adapted.liked_used,1)
        self.assertLess(adapted.target[0],t[0])
        self.assertGreater(adapted.target[3],t[3])
        self.assertEqual(adapt_target("sad",ADVANCED_PROFILES["sad"],self.engine.catalogue,s).target,ADVANCED_PROFILES["sad"])

    def test_hidden_feedback_push_and_bounds(self):
        s=new_library()
        set_feedback(s,"happy","demo03","hide")
        adapted=adapt_target("happy",(.99,1.,.8,0.),self.engine.catalogue,s)
        self.assertEqual(adapted.hidden_used,1)
        self.assertTrue(all(0<=x<=1 for x in adapted.target))
        self.assertGreaterEqual(adapted.target[0],.99)

    def test_missing_id_has_no_effect(self):
        s=new_library()
        set_feedback(s,"happy","not_in_catalogue","like")
        t=ADVANCED_PROFILES["happy"]
        self.assertEqual(adapt_target("happy",t,self.engine.catalogue,s).target,t)

    def test_portable_library_roundtrip(self):
        s=new_library()
        toggle_favorite(s,"demo01")
        set_feedback(s,"happy","demo02","like")
        s["profiles"]["happy"]={"target":[.7,.6,.5,.4],"weights":[3,2,1,1]}
        self.assertEqual(load_library(dump_library(s)),s)

    def test_import_rejects_invalid_schema_and_values(self):
        for content in (b"not-json",b'{"schema_version":2}',b'{"schema_version":1,"favorites":[123]}',
                        b'{"schema_version":1,"feedback":{"happy":{"demo01":"invalid"}}}',
                        b'{"schema_version":1,"profiles":{"happy":{"target":[0,0,1,2],"weights":[1,1,1,1]}}}',
                        b"x"*(MAX_IMPORT_BYTES+1)):
            with self.subTest(content=content[:30]):
                with self.assertRaises(ValueError):
                    load_library(content)

    def test_sessions_are_independent(self):
        a,b=new_library(),new_library()
        toggle_favorite(a,"demo01")
        set_feedback(a,"happy","demo03","hide")
        self.assertFalse(b["favorites"])
        self.assertFalse(b["feedback"]["happy"])


if __name__ == "__main__":
    unittest.main()
