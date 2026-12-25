"""Clean a track catalogue, then rank songs against an assumed mood profile."""

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURES = ["valence", "energy"]
EXTRA_FEATURES = ["danceability", "acousticness"]
REQUIRED_COLUMNS = ["track_id", "track_name", "artists", *FEATURES]
MOOD_PROFILES = {
    "happy": (0.8, 0.75),
    "sad": (0.2, 0.25),
    "calm": (0.6, 0.2),
    "energetic": (0.6, 0.9),
}
METHODS = (
    "raw_euclidean",
    "standard_euclidean",
    "minmax_euclidean",
    "minmax_cosine",
)


@dataclass(frozen=True)
class CleaningReport:
    input_rows: int
    invalid_rows_removed: int
    duplicate_ids_removed: int
    retained_rows: int

    def to_dict(self):
        return asdict(self)


def clean_catalogue(data: pd.DataFrame):
    """Keep only usable, uniquely identified tracks.

    Remove invalid metadata and missing/out-of-range feature values.
    Preserve the first valid row for each track_id in source order.
    Genre labels for repeated valid IDs are retained in genre_tags.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    columns = [*REQUIRED_COLUMNS, *(f for f in EXTRA_FEATURES if f in data.columns)]
    if "track_genre" in data.columns:
        columns.append("track_genre")
    if "popularity" in data.columns:
        columns.append("popularity")
    if "genre_tags" in data.columns:
        columns.append("genre_tags")
    clean = data.loc[:, columns].copy()

    for column in ("track_id", "track_name", "artists"):
        clean[column] = clean[column].astype("string").str.strip()

    for feature in FEATURES:
        clean[feature] = pd.to_numeric(clean[feature], errors="coerce")

    for feature in EXTRA_FEATURES:
        if feature in clean:
            clean[feature] = pd.to_numeric(clean[feature], errors="coerce")
            clean.loc[~clean[feature].between(0, 1), feature] = np.nan

    if "popularity" in clean:
        clean["popularity"] = pd.to_numeric(clean["popularity"], errors="coerce")
        clean.loc[~clean["popularity"].between(0, 100), "popularity"] = np.nan

    valid = (
        clean[["track_id", "track_name", "artists"]].notna().all(axis=1)
        & clean[["track_id", "track_name", "artists"]].ne("").fillna(False).all(axis=1)
        & clean["valence"].between(0, 1)
        & clean["energy"].between(0, 1)
    )
    clean = clean.loc[valid].copy()
    invalid_count = len(data) - len(clean)
    before_dedup = len(clean)
    if "track_genre" in clean:
        # Combine known genre labels from all valid rows for each track.
        tags = clean["track_genre"].fillna("").astype(str)
        if "genre_tags" in clean:
            tags = clean["genre_tags"].fillna("").astype(str) + "|" + tags
        tag_rows = clean[["track_id"]].assign(genre=tags.str.split("|")).explode("genre")
        tag_rows["genre"] = tag_rows["genre"].astype(str).str.strip()
        tag_rows = tag_rows[tag_rows["genre"].ne("")].drop_duplicates()
        combined = tag_rows.groupby("track_id", sort=False)["genre"].agg("|".join)
        clean["genre_tags"] = clean["track_id"].map(combined).fillna("")
    clean = clean.drop_duplicates(subset="track_id", keep="first").reset_index(drop=True)
    report = CleaningReport(len(data), invalid_count, before_dedup - len(clean), len(clean))
    if clean.empty:
        raise ValueError("No valid tracks remain after cleaning.")
    return clean, report


def load_catalogue(path):
    return clean_catalogue(pd.read_csv(path, dtype={"track_id": "string"}))


def rank_candidates(results: pd.DataFrame, k: int, *, ascending=True, genre=None,
                    min_popularity=None, unique_songs=False, max_per_artist=None, exclude_track_ids=None):
    """Apply identical optional filters, score ordering and variety constraints."""
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 1:
        raise ValueError("k must be a positive integer.")
    if min_popularity is not None:
        if not isinstance(min_popularity, (int, float, np.integer, np.floating)) or not 0 <= min_popularity <= 100:
            raise ValueError("min_popularity must be between 0 and 100.")
        if "popularity" not in results:
            raise ValueError("Catalogue has no popularity column.")
    if max_per_artist is not None:
        if not isinstance(max_per_artist, (int, np.integer)) or isinstance(max_per_artist, bool) or max_per_artist < 1:
            raise ValueError("max_per_artist must be a positive integer.")
    if genre is not None and "genre_tags" not in results:
        raise ValueError("Catalogue has no genre column.")

    results = results.dropna(subset=["score"])
    if exclude_track_ids is not None:
        results = results.loc[~results["track_id"].isin(exclude_track_ids)]
    if genre is not None:
        genre_key = str(genre).strip().casefold()
        if not genre_key:
            raise ValueError("Genre must not be empty.")
        results = results.loc[results["genre_tags"].map(
            lambda tags: genre_key in {part.strip().casefold() for part in tags.split("|")}
        )]
    if min_popularity is not None:
        results = results.loc[results["popularity"].ge(min_popularity)]
    if results.empty:
        raise ValueError("No tracks match this mood, method and selected filters.")
    results = results.sort_values(["score", "track_id"], ascending=[ascending, True])
    # Re-rank by accepting the nearest eligible songs without repeating a
    # normalized title + primary artist, or exceeding the artist cap.
    if unique_songs or max_per_artist is not None:
        selected = []
        seen_songs = set()
        artist_counts = {}
        for row in results.itertuples():
            primary_artist = " ".join(str(row.artists).split(";")[0].casefold().split())
            song_key = (" ".join(str(row.track_name).casefold().split()), primary_artist)
            if unique_songs and song_key in seen_songs:
                continue
            if max_per_artist is not None and artist_counts.get(primary_artist, 0) >= max_per_artist:
                continue
            selected.append(row.Index)
            seen_songs.add(song_key)
            artist_counts[primary_artist] = artist_counts.get(primary_artist, 0) + 1
            if len(selected) >= k:
                break
        results = results.loc[selected]
    results = results.head(k).reset_index(drop=True)
    results.insert(0, "rank", np.arange(1, len(results) + 1))
    return results


class Recommender:
    """Fit scalers once, then compute one score per track for each query."""

    def __init__(self, catalogue: pd.DataFrame):
        self._catalogue, self.report = clean_catalogue(catalogue)
        matrix = self._catalogue[FEATURES].to_numpy(dtype=float)
        self._matrices = {"raw": matrix}
        self._scalers = {
            "standard": StandardScaler(),
            "minmax": MinMaxScaler(),
        }
        for name, scaler in self._scalers.items():
            self._matrices[name] = scaler.fit_transform(matrix)

    @property
    def catalogue(self):
        return self._catalogue.copy()

    def recommend(self, mood: str, k: int = 5, method: str = "raw_euclidean",
                  *, genre=None, min_popularity=None, unique_songs=False, max_per_artist=None, exclude_track_ids=None):
        mood = str(mood).strip().lower()
        if mood not in MOOD_PROFILES:
            raise ValueError(f"Unknown mood {mood!r}; choose from {', '.join(MOOD_PROFILES)}.")
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 1:
            raise ValueError("k must be a positive integer.")
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}; choose from {', '.join(METHODS)}.")

        scale, metric = method.split("_", 1)
        target = np.array([MOOD_PROFILES[mood]], dtype=float)
        if scale != "raw":
            target = self._scalers[scale].transform(target)
        target = target.ravel()
        tracks = self._matrices[scale]

        if metric == "euclidean":
            scores = np.linalg.norm(tracks - target, axis=1)
            ascending = True
        else:
            target_norm = np.linalg.norm(target)
            if np.isclose(target_norm, 0):
                raise ValueError("Cosine similarity is undefined for a zero-norm mood target.")
            norms = np.linalg.norm(tracks, axis=1)
            scores = np.full(len(tracks), np.nan)
            valid = ~np.isclose(norms, 0)
            scores[valid] = np.clip(
                (tracks[valid] @ target) / (norms[valid] * target_norm), -1, 1
            )
            ascending = False

        results = self._catalogue.assign(score=scores)
        return rank_candidates(
            results, k, ascending=ascending, genre=genre, min_popularity=min_popularity,
            unique_songs=unique_songs, max_per_artist=max_per_artist, exclude_track_ids=exclude_track_ids
        )

    def compare(self, mood: str, k: int = 5):
        """Summarise adherence to the assumed profile; not mood accuracy."""
        baseline = self.recommend(mood, k, "raw_euclidean")
        baseline_ids = set(baseline["track_id"])
        v, e = MOOD_PROFILES[mood.strip().lower()]
        rows = []
        for method in METHODS:
            try:
                results = self.recommend(mood, k, method)
            except ValueError as exc:
                rows.append({"method": method, "status": str(exc)})
                continue
            ids = set(results["track_id"])
            rows.append({
                "method": method,
                "returned": len(results),
                "scored_candidates": int((~np.isclose(np.linalg.norm(self._matrices["minmax"], axis=1), 0)).sum()) if method == "minmax_cosine" else len(self._catalogue),
                "jaccard_vs_raw": len(ids & baseline_ids) / len(ids | baseline_ids),
                "mean_valence_deviation": (results["valence"] - v).abs().mean(),
                "mean_energy_deviation": (results["energy"] - e).abs().mean(),
                "unique_artist_entries": results["artists"].nunique(),
                "status": "ok",
            })
        return pd.DataFrame(rows)
