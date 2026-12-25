"""UI integration tests using Streamlit's native testing interface."""
from pathlib import Path
import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class TestApp(unittest.TestCase):
    def run_demo(self, classic=True):
        # A specific fixture path ensures tests remain repeatable even when the
        # user has placed a real dataset.csv alongside app.py.
        env = {"MOODIFY_DATASET": str(ROOT / "examples" / "demo.csv")}
        with patch.dict(os.environ, env):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            if classic:
                app.radio[1].set_value("Classic").run()
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertTrue(any("Demo mode" in w.value for w in app.warning))
        self.assertEqual(len(app.get("link_button")), 0)
        return app, env

    def test_mood_changes_ranking(self):
        app, env = self.run_demo()
        self.assertEqual(app.dataframe[0].value.iloc[0]["track_name"], "Demo Happy A")
        with patch.dict(os.environ, env):
            app.radio[0].set_value("Sad").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value.iloc[0]["track_name"], "Demo Sad A")

    def test_filters_and_track_count(self):
        app, env = self.run_demo()
        with patch.dict(os.environ, env):
            app.radio[0].set_value("Energetic")
            app.selectbox[0].set_value("demo-rock")
            app.slider[0].set_value(5)
            app.slider[1].set_value(80)
            app.run()
        self.assertFalse(app.exception)
        songs = app.dataframe[0].value["track_name"].tolist()
        self.assertEqual(songs, ["Demo Energetic A", "Demo Energetic B"])

    def test_method_comparison(self):
        app, env = self.run_demo()
        with patch.dict(os.environ, env):
            next(b for b in app.button if b.label == "Compare all baseline methods").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 2)
        self.assertEqual(len(app.dataframe[1].value), 4)

    def test_advanced_custom_profile_and_session_retention(self):
        app, env = self.run_demo(classic=False)
        def slider(label):
            return next(s for s in app.slider if s.label == label)
        with patch.dict(os.environ, env):
            for name, value in (("Valence",.2),("Energy",.25),("Danceability",.35),("Acousticness",.75)):
                slider(name).set_value(value)
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value.iloc[0]["track_name"], "Demo Sad A")
            app.radio[0].set_value("Sad").run()
            app.radio[0].set_value("Happy").run()
            self.assertEqual(slider("Valence").value,.2)
            self.assertEqual(app.dataframe[0].value.iloc[0]["track_name"],"Demo Sad A")
            next(b for b in app.button if b.label == "Reset profile").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value.iloc[0]["track_name"], "Demo Happy A")

    def test_nearest_clusters_and_comparison(self):
        app, env = self.run_demo(classic=False)
        with patch.dict(os.environ, env):
            app.radio[2].set_value("Nearest K-means clusters").run()
            next(s for s in app.slider if s.label == "Number of nearest clusters").set_value(1).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value["cluster"].nunique(),1)
            next(b for b in app.button if b.label == "Compare classic, weighted and clustered retrieval").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe),3)
        self.assertEqual(len(app.dataframe[-1].value),3)

    def test_zero_weights_message_and_reset(self):
        app, env = self.run_demo(classic=False)
        with patch.dict(os.environ, env):
            for s in app.slider:
                if s.label.endswith(" weight"):
                    s.set_value(0)
            app.run()
            self.assertTrue(any("at least one" in i.value for i in app.info))
            next(b for b in app.button if b.label == "Reset profile").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value.iloc[0]["track_name"],"Demo Happy A")

    def test_favorite_hide_and_restore(self):
        app, env = self.run_demo(classic=False)
        with patch.dict(os.environ, env):
            app.button(key="favorite::happy::demo01").click().run()
            self.assertIn("demo01", app.session_state["library"]["favorites"])
            self.assertEqual(app.button(key="favorite::happy::demo01").label,"Saved ✓")
            app.button(key="hide::happy::demo01").click().run()
            self.assertNotIn("Demo Happy A",app.dataframe[0].value.track_name.tolist())
            app.button(key="undo::happy::demo01").click().run()
            self.assertIn("Demo Happy A",app.dataframe[0].value.track_name.tolist())
            app.button(key="remove_favorite::demo01").click().run()
        self.assertFalse(app.exception)
        self.assertNotIn("demo01",app.session_state["library"]["favorites"])

    def test_liked_feedback_changes_effective_target_and_can_be_undone(self):
        app, env = self.run_demo(classic=False)
        with patch.dict(os.environ, env):
            app.button(key="like::happy::demo02").click().run()
            self.assertEqual(app.session_state["library"]["feedback"]["happy"]["demo02"],"like")
            self.assertTrue(any("Effective profile adjusted" in c.value for c in app.caption))
            app.button(key="undo::happy::demo02").click().run()
        self.assertFalse(app.exception)
        self.assertNotIn("demo02",app.session_state["library"]["feedback"]["happy"])

    def test_no_match_is_handled(self):
        app, env = self.run_demo()
        with patch.dict(os.environ, env):
            app.selectbox[0].set_value("demo-rock")
            app.slider[1].set_value(100)
            app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("No recommendations available" in i.value for i in app.info))


if __name__ == "__main__":
    unittest.main()
