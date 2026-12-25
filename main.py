"""Run Moodify on a local CSV from the command line."""
import argparse
from pathlib import Path
import sys
import pandas as pd
from moodify.engine import METHODS, MOOD_PROFILES, Recommender


def main():
    parser = argparse.ArgumentParser(description="Moodify: recommend tracks by mood")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to a CSV catalogue")
    parser.add_argument("--mood", choices=MOOD_PROFILES, default="happy")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--method", choices=METHODS, default="raw_euclidean")
    parser.add_argument("--compare", action="store_true", help="Compare all baseline methods")
    parser.add_argument("--genre", help="Only tracks with this genre label")
    parser.add_argument("--min-popularity", type=float, help="Optional popularity floor (0–100)")
    parser.add_argument("--unique-songs", action="store_true", help="Avoid repeated song titles by the same primary artist")
    parser.add_argument("--max-per-artist", type=int, help="Optional cap on recommendations per primary artist")
    args = parser.parse_args()
    try:
        raw = pd.read_csv(args.dataset, dtype={"track_id": "string"})
        engine = Recommender(raw)
        results = engine.recommend(
            args.mood, args.k, args.method, genre=args.genre,
            min_popularity=args.min_popularity, unique_songs=args.unique_songs,
            max_per_artist=args.max_per_artist
        )
        print("Cleaning audit:", engine.report.to_dict())
        print(f"\nMood: {args.mood} | Target (valence, energy): {MOOD_PROFILES[args.mood]}")
        print(f"Method: {args.method}")
        print("Score direction:", "lower is closer" if args.method.endswith("euclidean") else "higher is closer")
        print(results.to_string(index=False, float_format=lambda n: f"{n:.4f}"))
        if args.compare:
            print("\nMethod comparison (unfiltered baseline):")
            print(engine.compare(args.mood, args.k).to_string(index=False, float_format=lambda n: f"{n:.4f}"))
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"Moodify error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
