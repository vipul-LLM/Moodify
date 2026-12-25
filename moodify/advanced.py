"""Four-feature retrieval, user-tunable weights, and optional K-means candidate search."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .engine import FEATURES, EXTRA_FEATURES, MOOD_PROFILES, Recommender, rank_candidates

ADVANCED_FEATURES = [*FEATURES, *EXTRA_FEATURES]
ADVANCED_PROFILES = {
    "happy": (*MOOD_PROFILES["happy"], 0.70, 0.30),
    "sad": (*MOOD_PROFILES["sad"], 0.35, 0.75),
    "calm": (*MOOD_PROFILES["calm"], 0.40, 0.80),
    "energetic": (*MOOD_PROFILES["energetic"], 0.75, 0.20),
}
DEFAULT_WEIGHTS = (3.0, 3.0, 1.0, 1.0)
FEATURE_LABELS = {
    "valence": "Valence",
    "energy": "Energy",
    "danceability": "Danceability",
    "acousticness": "Acousticness",
}


def _vector(values, name):
    """Ensure every coordinate is numerical and finite."""
    try:
        arr = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must have four numerical values.") from exc
    if arr.shape != (len(ADVANCED_FEATURES),) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must have four finite numerical values in feature order.")
    return arr


def mood_target(mood, target=None):
    key = str(mood).strip().lower()
    if key not in ADVANCED_PROFILES:
        raise ValueError(f"Unknown mood {mood!r}; choose from {', '.join(ADVANCED_PROFILES)}.")
    target = _vector(ADVANCED_PROFILES[key] if target is None else target, "Target")
    if np.any((target < 0) | (target > 1)):
        raise ValueError("Each target feature must be between 0 and 1.")
    return target


def normalized_weights(weights=None):
    array = _vector(DEFAULT_WEIGHTS if weights is None else weights, "Weights")
    if np.any(array < 0) or array.max() == 0:
        raise ValueError("Weights must be nonnegative and at least one must be greater than zero.")
    array = array / array.max()
    return array / array.sum()


def weighted_distance(matrix, target, weights):
    """Weighted RMS distance on a four-dimensional, 0–1 feature space."""
    return np.sqrt(((matrix - target) ** 2) @ weights)


class AdvancedRecommender:
    """Use the cleaned catalogue and fit K-means on complete four-feature rows.

    The classic engine remains usable when optional feature columns are absent.
    Clusters are unsupervised groups of similar track features, not mood labels.
    """

    def __init__(self, engine: Recommender, n_clusters=8):
        catalogue = engine.catalogue
        missing = [feature for feature in ADVANCED_FEATURES if feature not in catalogue]
        if missing:
            raise ValueError("Advanced mode requires: " + ", ".join(missing) + ".")
        catalogue = catalogue.dropna(subset=ADVANCED_FEATURES).reset_index(drop=True)
        if catalogue.empty:
            raise ValueError("No tracks have all four valid audio features.")
        if not isinstance(n_clusters, (int, np.integer)) or isinstance(n_clusters, bool) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")

        self._catalogue = catalogue
        self._features = catalogue[ADVANCED_FEATURES].to_numpy(dtype=float)
        self.excluded_count = engine.report.retained_rows - len(catalogue)
        unique_count = len(np.unique(self._features, axis=0))
        cluster_count = min(int(n_clusters), unique_count)
        model = KMeans(n_clusters=cluster_count, random_state=42, n_init=5, max_iter=200)
        # Fixed seed and bounded thread count keep local training practical.
        with threadpool_limits(limits=2):
            labels = model.fit_predict(self._features)
        self._centers = model.cluster_centers_.copy()
        self._labels = labels
        self._catalogue = self._catalogue.assign(cluster=labels + 1)
        self.n_clusters = cluster_count
        self.training_inertia = float(model.inertia_)

    @property
    def catalogue(self):
        return self._catalogue.copy()

    def cluster_summary(self):
        summary = pd.DataFrame(self._centers, columns=ADVANCED_FEATURES)
        summary.insert(0, "cluster", np.arange(1, self.n_clusters + 1))
        summary["tracks"] = np.bincount(self._labels, minlength=self.n_clusters)
        return summary

    def nearest_clusters(self, mood, target=None, weights=None, limit=2):
        if not isinstance(limit, (int, np.integer)) or isinstance(limit, bool) or not 1 <= limit <= self.n_clusters:
            raise ValueError(f"Cluster limit must be from 1 to {self.n_clusters}.")
        target = mood_target(mood, target)
        weights = normalized_weights(weights)
        distance = weighted_distance(self._centers, target, weights)
        nearest = np.argsort(distance, kind="stable")[:limit]
        return [int(i + 1) for i in nearest if np.any(self._labels == i)]

    def recommend(self, mood, k=5, *, target=None, weights=None, cluster_limit=None,
                  mode="weighted", **filters):
        """Rank all eligible candidates or restrict to the nearest cluster centers."""
        target = mood_target(mood, target)
        weights = normalized_weights(weights)
        if mode not in ("weighted", "classic"):
            raise ValueError("Advanced mode must be 'weighted' or 'classic'.")
        if mode == "classic" and cluster_limit is not None:
            raise ValueError("Classic comparison must use all complete four-feature tracks.")
        rows = self._catalogue
        features = self._features
        if cluster_limit is not None:
            selected = self.nearest_clusters(mood, target, weights, cluster_limit)
            mask = np.isin(self._labels + 1, selected)
            rows = rows.loc[mask]
            features = features[mask]
        if mode == "classic":
            scores = np.linalg.norm(features[:, :2] - target[:2], axis=1)
        else:
            scores = weighted_distance(features, target, weights)
        candidates = rows.assign(score=scores)
        return rank_candidates(candidates, k, ascending=True, **filters)

    def compare(self, mood, k=10, *, target=None, weights=None, cluster_limit=2, **filters):
        """Compare on the complete-feature pool with the same query and preferences.

        All mean distances below are evaluated using the SAME four-dimensional
        weighted metric, regardless of the score used to rank each result.
        """
        target = mood_target(mood, target)
        w = normalized_weights(weights)
        cluster_limit = min(cluster_limit, self.n_clusters)
        groups = self.nearest_clusters(mood, target, w, cluster_limit)
        scopes = (
            ("Classic (2 features)", "classic", None, len(self._catalogue)),
            ("Weighted (4 features)", "weighted", None, len(self._catalogue)),
            (f"Weighted + {cluster_limit} nearest clusters", "weighted", cluster_limit,
             int(self._catalogue["cluster"].isin(groups).sum())),
        )
        rows = []
        baseline_ids = None
        result_ids = []
        full_weighted_ids = None
        for label, mode, limit, candidate_count in scopes:
            try:
                result = self.recommend(mood, k, target=target, weights=w, cluster_limit=limit,
                                        mode=mode, **filters)
            except ValueError as exc:
                rows.append({"method": label, "candidate_scope": candidate_count, "returned": 0, "status": str(exc)})
                result_ids.append(set())
                continue
            ids = set(result["track_id"])
            result_ids.append(ids)
            if mode == "weighted" and limit is None:
                full_weighted_ids = ids
            if mode == "classic":
                baseline_ids = ids
            matrix = result[ADVANCED_FEATURES].to_numpy(dtype=float)
            deviations = np.abs(matrix - target).mean(axis=0)
            record = {
                "method": label,
                "candidate_scope": candidate_count,
                "returned": len(result),
                "mean_weighted_distance": float(weighted_distance(matrix, target, w).mean()),
                "jaccard_vs_classic": len(ids & baseline_ids) / len(ids | baseline_ids) if baseline_ids else np.nan,
                **{f"mean_{feature}_deviation": float(value) for feature, value in zip(ADVANCED_FEATURES, deviations)},
                "status": "ok",
            }
            rows.append(record)
        for record, ids in zip(rows, result_ids):
            record["jaccard_vs_full_weighted"] = (len(ids & full_weighted_ids) / len(ids | full_weighted_ids)
                                                  if ids and full_weighted_ids else np.nan)
        return pd.DataFrame(rows)
