"""Moodify — Streamlit music discovery frontend.

Run: python -m streamlit run app.py
Put dataset.csv next to this file or upload a CSV through the sidebar.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import re

import altair as alt
import pandas as pd
import streamlit as st

from moodify.engine import METHODS, MOOD_PROFILES, REQUIRED_COLUMNS, EXTRA_FEATURES, Recommender
from moodify.advanced import (
    ADVANCED_FEATURES, ADVANCED_PROFILES, DEFAULT_WEIGHTS,
    FEATURE_LABELS, AdvancedRecommender,
)
from moodify.personalization import (
    new_library, dump_library, load_library, toggle_favorite, set_feedback,
    hidden_tracks, adapt_target,
)


ROOT = Path(__file__).resolve().parent
MOOD_LABELS = {
    "Happy": "happy",
    "Sad": "sad",
    "Calm": "calm",
    "Energetic": "energetic",
}
MOOD_COPY = {
    "happy": "Bright, upbeat, and positive",
    "sad": "Soft, reflective, and low intensity",
    "calm": "Gentle, mellow, and relaxed",
    "energetic": "High intensity and momentum",
}
METHOD_LABELS = {
    "raw_euclidean": "Euclidean distance (recommended)",
    "standard_euclidean": "Standard-scaled Euclidean",
    "minmax_euclidean": "Min-max-scaled Euclidean",
    "minmax_cosine": "Min-max cosine similarity",
}
assert set(METHOD_LABELS) == set(METHODS)


def read_engine(source):
    # Bound server-side workload and keep only fields the app actually uses.
    needed = set(REQUIRED_COLUMNS + EXTRA_FEATURES + ["track_genre", "popularity"])
    data = pd.read_csv(source, dtype={"track_id": "string"},
                       usecols=lambda column: column in needed, nrows=200_001)
    if len(data) > 200_000:
        raise ValueError("The public demo supports catalogues of up to 200,000 rows.")
    return Recommender(data)


@st.cache_resource(show_spinner=False, max_entries=2)
def engine_from_path(path: str, modified_ns: int, size: int):
    """Cache until the selected local file changes."""
    return read_engine(path)


@st.cache_resource(show_spinner=False, max_entries=2)
def engine_from_bytes(content: bytes):
    if len(content) > 32 * 1024 * 1024:
        raise ValueError("Upload a CSV no larger than 32 MB.")
    return read_engine(BytesIO(content))


@st.cache_resource(show_spinner=False, max_entries=2)
def advanced_from_engine(source_key, _engine):
    # source_key identifies exact catalogue bytes/local file version.
    return AdvancedRecommender(_engine)


def session_library():
    if "library" not in st.session_state:
        st.session_state.library = new_library()
    return st.session_state.library


def export_state():
    state = session_library()
    for mood, defaults in ADVANCED_PROFILES.items():
        state["profiles"][mood] = {
            "target": [float(st.session_state.get(f"saved::target::{mood}::{f}", d))
                       for f, d in zip(ADVANCED_FEATURES, defaults)],
            "weights": [int(st.session_state.get(f"saved::weight::{mood}::{f}", d))
                        for f, d in zip(ADVANCED_FEATURES, DEFAULT_WEIGHTS)],
        }
    return dump_library(state)


def import_state(content):
    try:
        state = load_library(content)
        st.session_state.library = state
        for mood, defaults in ADVANCED_PROFILES.items():
            profile = state["profiles"].get(mood, {"target": defaults, "weights": DEFAULT_WEIGHTS})
            for prefix, key_name in (("target", "target"), ("weight", "weights")):
                for feature, value in zip(ADVANCED_FEATURES, profile[key_name]):
                    key = f"{prefix}::{mood}::{feature}"
                    st.session_state[key] = value
                    st.session_state[f"saved::{key}"] = value
        st.session_state["_library_message"] = ("success", "Your saved library and mood profiles are restored.")
    except ValueError as exc:
        st.session_state["_library_message"] = ("error", str(exc))


def save_track(track_id):
    try:
        toggle_favorite(session_library(), str(track_id))
    except ValueError as exc:
        st.session_state["_library_message"] = ("error", str(exc))


def rate_track(mood, track_id, rating):
    try:
        set_feedback(session_library(), mood, str(track_id), rating)
    except ValueError as exc:
        st.session_state["_library_message"] = ("error", str(exc))


def clear_mood_feedback(mood):
    session_library()["feedback"][mood].clear()


def render_library(catalogue, demo, mood):
    state = session_library()
    st.subheader("Saved tracks")
    st.caption(f"{len(state['favorites'])} saved · export your library in the sidebar to keep it between browser sessions.")
    by_id = catalogue.set_index("track_id")
    if not state["favorites"]:
        st.info("Save a track from your recommendations to build your library.")
    for track_id in state["favorites"][:100]:
        with st.container(border=True):
            left, center, right = st.columns([3.1,1.3,1.2], vertical_alignment="center")
            with left:
                if track_id in by_id.index:
                    row = by_id.loc[track_id]
                    st.markdown(f"**{markdown_safe(row.track_name)}**")
                    st.caption(markdown_safe(artist_text(row.artists)))
                else:
                    st.caption("Saved track unavailable in the current catalogue.")
            with center:
                url = spotify_url(track_id, demo)
                if url:
                    st.link_button("Open track ↗", url, width="stretch")
            with right:
                st.button("Remove", key=f"remove_favorite::{track_id}", on_click=save_track, args=(track_id,), width="stretch")
    if len(state["favorites"]) > 100:
        st.caption("First 100 saved tracks shown. The JSON export includes your full library.")
    st.subheader("Your mood feedback")
    for feedback_mood in ADVANCED_PROFILES:
        feedback = state["feedback"][feedback_mood]
        likes = sum(value == "like" for value in feedback.values())
        hides = sum(value == "hide" for value in feedback.values())
        with st.expander(f"{feedback_mood.title()} · {likes} liked, {hides} hidden", expanded=feedback_mood==mood):
            if not feedback:
                st.caption("No feedback for this mood yet.")
            else:
                for track_id, rating in list(feedback.items())[:100]:
                    x,y = st.columns([3.5,1.5],vertical_alignment="center")
                    with x:
                        if track_id in by_id.index:
                            row = by_id.loc[track_id]
                            st.write(markdown_safe(row.track_name))
                            st.caption(markdown_safe(artist_text(row.artists)))
                        else:
                            st.caption("Track unavailable in the current catalogue.")
                    with y:
                        label = "Undo like" if rating == "like" else "Restore"
                        st.button(label,key=f"undo::{feedback_mood}::{track_id}",
                                  on_click=rate_track,args=(feedback_mood,track_id,rating),width="stretch")
                if len(feedback)>100:
                    st.caption("First 100 feedback entries shown.")
                st.button("Clear this mood's feedback", key=f"clear::{feedback_mood}",
                          on_click=clear_mood_feedback, args=(feedback_mood,))


def remember_slider(widget_key):
    st.session_state[f"saved::{widget_key}"] = st.session_state[widget_key]


def reset_profile(mood):
    for prefix, values in (("target", ADVANCED_PROFILES[mood]), ("weight", DEFAULT_WEIGHTS)):
        for feature, value in zip(ADVANCED_FEATURES, values):
            key = f"{prefix}::{mood}::{feature}"
            value = int(value) if prefix == "weight" else float(value)
            st.session_state[key] = value
            st.session_state[f"saved::{key}"] = value


def profile_controls(mood, explorer):
    """Remember custom profiles for each mood for the current session."""
    target, weights = [], []
    with st.expander("Personalize your mood profile"):
        st.caption("Move the target sliders to describe the music you want. Set a weight to 0 to ignore that feature.")
        a, b = st.columns(2)
        with a:
            st.markdown("**Audio feature targets**")
            for feature, default in zip(ADVANCED_FEATURES, ADVANCED_PROFILES[mood]):
                key = f"target::{mood}::{feature}"
                target.append(st.slider(
                    FEATURE_LABELS[feature], 0.0, 1.0,
                    float(st.session_state.get(f"saved::{key}", default)), step=0.05,
                    key=key, on_change=remember_slider, args=(key,),
                ))
        with b:
            st.markdown("**Feature importance**")
            for feature, default in zip(ADVANCED_FEATURES, DEFAULT_WEIGHTS):
                key = f"weight::{mood}::{feature}"
                weights.append(st.slider(
                    f"{FEATURE_LABELS[feature]} weight", 0, 5,
                    int(st.session_state.get(f"saved::{key}", default)),
                    key=key, on_change=remember_slider, args=(key,),
                ))
        st.button("Reset profile", on_click=reset_profile, args=(mood,))
        st.caption("Your settings are remembered for each mood in this session. Export your library to save them for next time.")
    scope = st.radio("Candidate search", ["All eligible tracks", "Nearest K-means clusters"], horizontal=True)
    limit = None
    if scope == "Nearest K-means clusters":
        if explorer.n_clusters == 1:
            limit = 1
        else:
            limit = st.slider("Number of nearest clusters", 1, explorer.n_clusters, min(2, explorer.n_clusters))
    return target, weights, limit


@st.cache_data(show_spinner=False)
def get_genres(tags):
    return sorted({part.strip() for item in tags for part in str(item).split("|") if part.strip()}, key=str.casefold)


def markdown_safe(text):
    """Prevent catalogue text from being interpreted as Markdown or links."""
    return re.sub(r'([\\`*_{}\[\]()#+\-.!<>|])', r'\\\1', str(text))


def artist_text(value):
    return ", ".join(str(value).split(";"))


def spotify_url(track_id, demo=False):
    """Only generate official track links for well-formed IDs; never stream music."""
    candidate = str(track_id)
    if not demo and re.fullmatch(r"[A-Za-z0-9]{22}", candidate):
        return "https://open.spotify.com/track/" + candidate
    return None


def export_csv(results: pd.DataFrame) -> bytes:
    """Escape formula-like strings for use in spreadsheet software."""
    data = results.copy()
    data["artists"] = data["artists"].map(artist_text)
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].map(
            lambda s: "'" + s if isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@")) else s
        )
    return data.to_csv(index=False).encode("utf-8-sig")


def mood_chart(results, target):
    chart_data = results[["track_name", "artists", "valence", "energy"]].copy()
    chart_data["artists"] = chart_data["artists"].map(artist_text)
    chart_data["kind"] = "Recommendation"
    target_data = pd.DataFrame([{
        "track_name": "Mood target", "artists": "",
        "valence": target[0], "energy": target[1], "kind": "Mood target"
    }])
    combined = pd.concat([chart_data, target_data], ignore_index=True)
    return (
        alt.Chart(combined)
        .mark_point(filled=True, opacity=0.85, size=135, stroke="#11151B", strokeWidth=1)
        .encode(
            x=alt.X("valence:Q", title="Valence (positivity)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("energy:Q", title="Energy (intensity)", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("kind:N", title=None, scale=alt.Scale(
                domain=["Recommendation", "Mood target"], range=["#79D5B5", "#F8CB7C"]
            )),
            shape=alt.Shape("kind:N", title=None, scale=alt.Scale(
                domain=["Recommendation", "Mood target"], range=["circle", "diamond"]
            ), legend=None),
            tooltip=[
                alt.Tooltip("track_name:N", title="Track"),
                alt.Tooltip("artists:N", title="Artists"),
                alt.Tooltip("valence:Q", format=".3f"),
                alt.Tooltip("energy:Q", format=".3f"),
            ],
        )
        .properties(height=255)
    )


def main():
    st.set_page_config(page_title="Moodify", page_icon="♫", layout="wide")
    library = session_library()
    st.markdown("""
    <style>
        .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 2.5rem; }
        .moodify-hero {
            position: relative; overflow: hidden; padding: 2.15rem 2.25rem 1.85rem;
            margin-bottom: 1.4rem; border-radius: 22px; color: #f3f9f4;
            background: radial-gradient(ellipse at 93% 10%, #376B56 0, transparent 58%),
                        linear-gradient(120deg, #1C2F2A 0%, #1D3C37 52%, #19282D 100%);
            border: 1px solid #42645A;
        }
        .moodify-hero:after {
            content: ""; position:absolute; inset:-80px -50px auto auto; width:320px; height:320px;
            border-radius:50%; border:1px solid #b6f9db35; box-shadow:
                0 0 0 24px #b6f9db16, 0 0 0 48px #b6f9db10, 0 0 0 72px #b6f9db08;
            pointer-events:none;
        }
        .moodify-brand { color:#B7F4D4; font-size:1rem; font-weight:800; letter-spacing:.01em; }
        .moodify-hero h1 {font-size: clamp(2rem, 4vw, 3.15rem); line-height:1.1; letter-spacing:-.045em; padding: .5rem 0; color:#F5FAF6;}
        .moodify-hero p {font-size:1.03rem; margin:.35rem 0 0; max-width:550px; color:#D5E9DF;}
        [data-testid="stMetricValue"] { font-size: 1.85rem; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
        .stDownloadButton button, .stLinkButton a { border-radius: 10px; }
        @media (max-width: 700px) {
            .moodify-hero {padding:1.5rem 1.25rem;}
            .moodify-hero:after {display:none;}
            .block-container { padding-top:1.05rem; }
        }
    </style>
    <div class="moodify-hero">
        <div class="moodify-brand">♫ &nbsp; Moodify</div>
        <h1>Find music for how you feel.</h1>
        <p>Choose a mood and discover tracks matched to your listening preferences.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Your preferences")
        uploaded = st.file_uploader(
            "Music catalogue (CSV)", type=["csv"],
            help="Upload your Spotify audio-features dataset, or place dataset.csv next to app.py.",
        )

    demo = False
    try:
        with st.spinner("Preparing music catalogue…"):
            if uploaded is not None:
                content = uploaded.getvalue()
                source_key = sha256(content).hexdigest()[:16]
                engine = engine_from_bytes(content)
                source_name = uploaded.name
            else:
                configured = os.environ.get("MOODIFY_DATASET")
                local_path = Path(configured).expanduser() if configured else ROOT / "dataset.csv"
                if not local_path.is_file():
                    if configured:
                        raise FileNotFoundError("MOODIFY_DATASET points to a missing file. Upload a CSV or correct that path.")
                    local_path = ROOT / "examples" / "demo.csv"
                    demo = True
                demo = local_path.resolve() == (ROOT / "examples" / "demo.csv").resolve()
                stat = local_path.stat()
                source_key = sha256(f"{local_path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}".encode()).hexdigest()[:16]
                engine = engine_from_path(str(local_path.resolve()), stat.st_mtime_ns, stat.st_size)
                source_name = local_path.name
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Could not load the catalogue: {exc}")
        st.info("Choose a valid CSV in the sidebar containing track_id, track_name, artists, valence and energy.")
        st.stop()

    catalogue = engine.catalogue
    advanced_available = (
        all(feature in catalogue for feature in ADVANCED_FEATURES)
        and catalogue[ADVANCED_FEATURES].notna().all(axis=1).any()
    )
    modes = ["Advanced", "Classic"] if advanced_available else ["Classic"]
    current_mode = st.session_state.get("engine_mode", modes[0])
    if current_mode not in modes:
        current_mode = modes[0]
    if demo:
        st.warning("Demo mode — all tracks are fictional. Upload your actual dataset.csv to get real recommendations.")
    with st.sidebar:
        st.caption(f"{'Demo data' if demo else markdown_safe(source_name)} · {len(catalogue):,} unique tracks")
        if "genre_tags" in catalogue:
            genre_choices = ["All genres", *get_genres(tuple(catalogue["genre_tags"].unique()))]
            genre_label = st.selectbox("Genre", genre_choices, key=f"genre_{source_key}")
            genre = None if genre_label == "All genres" else genre_label
        else:
            genre = None
        k = st.slider("Number of tracks", min_value=5, max_value=30, value=10, step=5)
        if "popularity" in catalogue and catalogue["popularity"].notna().any():
            floor = st.slider("Minimum popularity", 0, 100, 0, step=5, help="Optional catalogue score; 0 means no filter.")
            min_popularity = floor if floor > 0 else None
        else:
            min_popularity = None
        st.checkbox("Avoid repeated songs", value=True, key="unique_songs")
        st.checkbox("One track per primary artist", value=False, key="artist_cap")
        method = "raw_euclidean"
        if current_mode == "Classic":
            with st.expander("Classic similarity settings"):
                method = st.selectbox("Similarity method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
                st.caption("Euclidean matches absolute feature values. Cosine compares direction and may return tracks with different intensity.")
        with st.expander("Save or restore your library"):
            st.caption("No account required. Favorites, mood settings and feedback stay in this session until you export them.")
            st.download_button("Export my library (.json)", data=export_state(), file_name="moodify-library.json",
                               mime="application/json", width="stretch")
            restore = st.file_uploader("Import a Moodify library", type=["json"], key="restore_library")
            if restore is not None:
                st.button("Restore saved library", on_click=import_state, args=(restore.getvalue(),), width="stretch")
            message=st.session_state.pop("_library_message",None)
            if message:
                (st.success if message[0]=="success" else st.error)(message[1])
        with st.expander("Dataset details"):
            a = engine.report
            st.write(f"Source rows: {a.input_rows:,}")
            st.write(f"Invalid rows removed: {a.invalid_rows_removed:,}")
            st.write(f"Duplicate track IDs removed: {a.duplicate_ids_removed:,}")
            st.write(f"Usable tracks: {a.retained_rows:,}")
            st.caption("Audio features and popularity values come from this dataset, not a live Spotify API.")

    st.subheader("How are you feeling?")
    chosen = st.radio("Mood", list(MOOD_LABELS), horizontal=True, label_visibility="collapsed")
    mood = MOOD_LABELS[chosen]
    target = MOOD_PROFILES[mood]
    st.caption(MOOD_COPY[mood])
    if advanced_available:
        mode = st.radio("Recommendation engine", modes, horizontal=True, key="engine_mode",
                        index=modes.index(current_mode), help="Advanced uses four weighted features and optional K-means filtering.")
    else:
        mode = "Classic"
        st.caption("Classic mode: advanced recommendations require valid danceability and acousticness columns.")
    advanced_mode = mode == "Advanced"
    explorer = None
    weights, cluster_limit = None, None
    filters = dict(
        genre=genre, min_popularity=min_popularity,
        unique_songs=st.session_state.unique_songs,
        max_per_artist=1 if st.session_state.artist_cap else None,
        exclude_track_ids=hidden_tracks(library, mood),
    )

    try:
        if advanced_mode:
            with st.spinner("Preparing K-means audio groups…"):
                explorer = advanced_from_engine(source_key, engine)
            target, weights, cluster_limit = profile_controls(mood, explorer)
            if st.toggle("Adapt recommendations to my feedback", value=True,
                         help="Uses only feedback you give for the selected mood; disable to use your exact saved profile."):
                adapted = adapt_target(mood, target, catalogue, library)
                target = adapted.target
                if adapted.liked_used or adapted.hidden_used:
                    st.caption(f"Effective profile adjusted using {adapted.liked_used} liked and {adapted.hidden_used} hidden tracks for this mood.")
            if cluster_limit and sum(weights)>0:
                groups = explorer.nearest_clusters(mood, target=target, weights=weights, limit=cluster_limit)
                summary = explorer.cluster_summary()
                count = summary.loc[summary["cluster"].isin(groups), "tracks"].sum()
                st.caption(f"Searching clusters {', '.join(map(str, groups))}: {count:,} tracks before preference filters.")
            results = explorer.recommend(mood, k, target=target, weights=weights,
                                         cluster_limit=cluster_limit, **filters)
        else:
            results = engine.recommend(mood, k, method, **filters)
    except ValueError as exc:
        st.info(f"No recommendations available: {exc}")
        st.caption("Try another genre, lower the popularity requirement, select all tracks, clear the artist limit, or keep at least one feature weight above zero.")
        render_library(catalogue, demo, mood)
        return

    discovery, insights, saved = st.tabs(["Your recommendations", "Algorithm insights", "My library"])
    with discovery:
        list_col, analysis_col = st.columns([1.65, 1], gap="large")
        with list_col:
            st.subheader(f"{chosen} mix")
            order = "weighted distance" if advanced_mode else "closest distance" if method.endswith("euclidean") else "highest similarity"
            st.caption(f"{len(results)} tracks selected · ranked by {order}")
            if len(results) < k:
                st.info(f"Only {len(results)} eligible tracks match these preferences.")
            for row in results.itertuples(index=False):
                with st.container(border=True):
                    left, right = st.columns([3.3, 1.2], vertical_alignment="center")
                    with left:
                        st.markdown(f"**{int(row.rank)}. {markdown_safe(row.track_name)}**")
                        st.caption(markdown_safe(artist_text(row.artists)))
                        tags = getattr(row, "genre_tags", "")
                        details = []
                        if tags:
                            details.append(markdown_safe(tags.replace("|", " · ")))
                        pop = getattr(row, "popularity", None)
                        if pop is not None and pd.notna(pop):
                            details.append(f"Popularity {int(pop)}/100")
                        if details:
                            st.caption("  |  ".join(details))
                    with right:
                        url = spotify_url(row.track_id, demo)
                        if url:
                            st.link_button("Open track ↗", url, width="stretch")
                        else:
                            st.caption("Demo track" if demo else "No track link")
                    track_id = str(row.track_id)
                    liked = library["feedback"][mood].get(track_id) == "like"
                    favorited = track_id in library["favorites"]
                    one, two, three = st.columns(3)
                    one.button("Saved ✓" if favorited else "Save", key=f"favorite::{mood}::{track_id}",
                               on_click=save_track, args=(track_id,), width="stretch")
                    two.button("Liked ✓" if liked else "Like", key=f"like::{mood}::{track_id}",
                               on_click=rate_track, args=(mood,track_id,"like"), width="stretch")
                    three.button("Hide", key=f"hide::{mood}::{track_id}",
                                 on_click=rate_track, args=(mood,track_id,"hide"), width="stretch")
            st.download_button(
                "Download recommendations (.csv)", data=export_csv(results),
                file_name=f"moodify-{mood}.csv", mime="text/csv",
                width="stretch",
            )
        with analysis_col:
            with st.container(border=True):
                st.subheader("Mood profile")
                x, y = st.columns(2)
                x.metric("Valence target", f"{target[0]:.2f}")
                y.metric("Energy target", f"{target[1]:.2f}")
                if advanced_mode:
                    u, v = st.columns(2)
                    u.metric("Danceability target", f"{target[2]:.2f}")
                    v.metric("Acousticness target", f"{target[3]:.2f}")
                st.altair_chart(mood_chart(results, target), width="stretch")
                st.caption("The diamond is the mood target; circles are recommended tracks. This chart shows valence and energy only.")
                if advanced_mode:
                    st.caption(f"K-means catalogue: {explorer.n_clusters} groups, {len(explorer.catalogue):,} tracks with complete audio features.")
            with st.expander("How are songs ranked?"):
                if advanced_mode:
                    st.write("Moodify ranks tracks by a weighted distance across valence, energy, danceability and acousticness. Optional K-means filtering searches the nearest cluster centers first.")
                else:
                    st.write("Moodify compares energy and valence to a starting mood profile, then filters by your preferences and ranks the eligible songs.")
                st.caption("The scores describe similarity to a chosen target; they are not probabilities, verified emotional labels or guaranteed listener preferences.")

    with insights:
        st.subheader("Recommendation method")
        st.write("Weighted four-feature distance" if advanced_mode else METHOD_LABELS[method])
        valence_error = (results["valence"] - target[0]).abs().mean()
        energy_error = (results["energy"] - target[1]).abs().mean()
        cols = st.columns(3)
        cols[0].metric("Mean valence deviation", f"{valence_error:.3f}")
        cols[1].metric("Mean energy deviation", f"{energy_error:.3f}")
        cols[2].metric("Tracks returned", len(results))
        if advanced_mode:
            more = st.columns(2)
            more[0].metric("Mean danceability deviation", f"{(results['danceability'] - target[2]).abs().mean():.3f}")
            more[1].metric("Mean acousticness deviation", f"{(results['acousticness'] - target[3]).abs().mean():.3f}")
        st.caption("Deviation is measured on the original 0–1 feature scales, not predictive accuracy.")
        display_cols = ["rank", "track_name", "artists", "valence", "energy", "score"]
        if advanced_mode:
            display_cols = ["rank", "track_name", "artists", *ADVANCED_FEATURES, "cluster", "score"]
        score_label = "Weighted distance ↓" if advanced_mode else "Distance ↓" if method.endswith("euclidean") else "Similarity ↑"
        st.dataframe(results[display_cols], hide_index=True, width="stretch",
                     column_config={
                         "rank": "Rank", "track_name": "Track", "artists": "Artists",
                         "valence": st.column_config.NumberColumn("Valence", format="%.3f"),
                         "energy": st.column_config.NumberColumn("Energy", format="%.3f"),
                         "score": st.column_config.NumberColumn(score_label, format="%.5f"),
                     })
        if advanced_mode:
            st.subheader("K-means groups")
            summary = explorer.cluster_summary()
            st.dataframe(summary.round(3), hide_index=True, width="stretch")
            st.caption("The table shows cluster centroids and track counts. Cluster numbers are identifiers, not validated mood classifications.")
            if explorer.excluded_count:
                st.caption(f"{explorer.excluded_count:,} classic tracks lack valid extra features and are excluded in advanced mode.")
            if st.button("Compare classic, weighted and clustered retrieval"):
                try:
                    comparison = explorer.compare(mood, k, target=target, weights=weights,
                                                  cluster_limit=cluster_limit or min(2, explorer.n_clusters), **filters)
                    st.dataframe(comparison.round(4), hide_index=True, width="stretch")
                    st.caption("All three methods use the same four-feature-valid catalogue and preference settings. Clustered retrieval searches a smaller candidate scope. Scores measure target fit, not listener satisfaction.")
                except ValueError as exc:
                    st.info(f"Comparison unavailable: {exc}")
        elif st.button("Compare all baseline methods"):
            try:
                comparison = engine.compare(mood, k)
                st.dataframe(comparison, hide_index=True, width="stretch")
                st.caption("Unfiltered comparison; cosine excludes zero-norm tracks. It compares target adherence, not true mood accuracy.")
            except ValueError as exc:
                st.info(f"Comparison unavailable: {exc}")

    with saved:
        render_library(catalogue, demo, mood)


if __name__ == "__main__":
    main()
