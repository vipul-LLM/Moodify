"""Session-local preferences, feedback and versioned, portable library exports."""

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .advanced import ADVANCED_FEATURES, ADVANCED_PROFILES, DEFAULT_WEIGHTS, mood_target

SCHEMA_VERSION = 1
MAX_RECORDS = 10_000
MAX_IMPORT_BYTES = 2_000_000


def new_library():
    return {
        "schema_version": SCHEMA_VERSION,
        "favorites": [],
        "feedback": {mood: {} for mood in ADVANCED_PROFILES},
        "profiles": {},
    }


def _track_id(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError("Track IDs must be non-empty strings of at most 128 characters.")
    return value


def validate_library(value):
    """Never trust a user-uploaded profile file; return validated plain data."""
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported Moodify profile format.")
    result = new_library()
    favorites = value.get("favorites", [])
    if not isinstance(favorites, list) or len(favorites) > MAX_RECORDS:
        raise ValueError("Invalid or oversized favorites list.")
    result["favorites"] = list(dict.fromkeys(_track_id(track) for track in favorites))
    feedback = value.get("feedback", {})
    if not isinstance(feedback, dict) or len(feedback) > len(ADVANCED_PROFILES):
        raise ValueError("Invalid mood feedback.")
    total = 0
    for mood, entries in feedback.items():
        if mood not in ADVANCED_PROFILES or not isinstance(entries, dict):
            raise ValueError("Invalid mood feedback.")
        total += len(entries)
        if total > MAX_RECORDS:
            raise ValueError("Too many feedback entries.")
        for track, rating in entries.items():
            if rating not in ("like", "hide"):
                raise ValueError("Feedback must be 'like' or 'hide'.")
            result["feedback"][mood][_track_id(track)] = rating

    profiles = value.get("profiles", {})
    if not isinstance(profiles, dict) or len(profiles) > len(ADVANCED_PROFILES):
        raise ValueError("Invalid saved profiles.")
    for mood, profile in profiles.items():
        if mood not in ADVANCED_PROFILES or not isinstance(profile, dict):
            raise ValueError("Invalid saved mood profile.")
        target = profile.get("target")
        weights = profile.get("weights")
        if not isinstance(target, list) or len(target) != 4 or not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in target):
            raise ValueError("Saved targets must contain four numbers between 0 and 1.")
        if not isinstance(weights, list) or len(weights) != 4 or not all(type(x) is int and 0 <= x <= 5 for x in weights):
            raise ValueError("Saved weights must contain four integers between 0 and 5.")
        # Match the UI slider increment. All-zero weights are allowed to be
        # saved as an incomplete preference draft; retrieval reports an error.
        result["profiles"][mood] = {"target": [round(round(float(x) * 20) / 20, 2) for x in target],
                                    "weights": list(weights)}
    return result


def load_library(content: bytes):
    if len(content) > MAX_IMPORT_BYTES:
        raise ValueError("Moodify profile files must be smaller than 2 MB.")
    try:
        value = json.loads(content)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError("That is not a valid Moodify JSON profile.") from exc
    return validate_library(value)


def dump_library(state):
    return json.dumps(validate_library(state), ensure_ascii=False, indent=2).encode("utf-8")


def toggle_favorite(state, track_id):
    track_id = _track_id(track_id)
    if track_id in state["favorites"]:
        state["favorites"].remove(track_id)
    elif len(state["favorites"]) < MAX_RECORDS:
        state["favorites"].append(track_id)
    else:
        raise ValueError("Your favorites library is full.")


def set_feedback(state, mood, track_id, rating):
    """Press the same rating again to undo it; a new rating replaces the old one."""
    track_id = _track_id(track_id)
    if mood not in ADVANCED_PROFILES or rating not in ("like", "hide"):
        raise ValueError("Invalid mood or feedback.")
    entries = state["feedback"][mood]
    if entries.get(track_id) == rating:
        del entries[track_id]
    else:
        if track_id not in entries and sum(len(v) for v in state["feedback"].values()) >= MAX_RECORDS:
            raise ValueError("Your feedback history is full.")
        entries[track_id] = rating


def hidden_tracks(state, mood):
    return {track_id for track_id, rating in state["feedback"].get(mood, {}).items() if rating == "hide"}


@dataclass(frozen=True)
class AdaptedTarget:
    target: tuple
    liked_used: int
    hidden_used: int


def adapt_target(mood, target, catalogue, state):
    """Conservatively pull a query toward liked and away from hidden tracks.

    Adjustment strengths shrink toward zero for very small feedback histories.
    The user's explicit targets are never overwritten; an effective query is
    computed independently for the current mood and catalogue.
    """
    base = mood_target(mood, target)
    ratings = state["feedback"].get(mood, {})
    if not ratings or not all(feature in catalogue for feature in ADVANCED_FEATURES):
        return AdaptedTarget(tuple(base), 0, 0)
    matched = catalogue[catalogue["track_id"].isin(ratings)].dropna(subset=ADVANCED_FEATURES).copy()
    matched["feedback"] = matched["track_id"].map(ratings)
    liked = matched.loc[matched.feedback.eq("like"), ADVANCED_FEATURES]
    hidden = matched.loc[matched.feedback.eq("hide"), ADVANCED_FEATURES]
    effective = base.copy()
    if len(liked):
        alpha = .35 * len(liked) / (len(liked) + 3)
        effective += alpha * (liked.to_numpy(dtype=float).mean(axis=0) - base)
    if len(hidden):
        beta = .20 * len(hidden) / (len(hidden) + 3)
        effective -= beta * (hidden.to_numpy(dtype=float).mean(axis=0) - base)
    return AdaptedTarget(tuple(np.clip(effective, 0, 1)), len(liked), len(hidden))
