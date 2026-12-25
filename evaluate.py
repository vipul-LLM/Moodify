"""Compare Phase 4 methods offline on your own catalogue."""
import argparse
import pandas as pd

from moodify.engine import Recommender
from moodify.advanced import ADVANCED_PROFILES, AdvancedRecommender


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--k", default=10, type=int)
    args = parser.parse_args()
    engine = Recommender(pd.read_csv(args.dataset, dtype={"track_id": "string"}))
    advanced = AdvancedRecommender(engine)
    print("Cleaning:", engine.report.to_dict())
    print("Complete four-feature tracks:", len(advanced.catalogue))
    print("\nCluster centroids:")
    print(advanced.cluster_summary().round(3).to_string(index=False))
    for mood in ADVANCED_PROFILES:
        print(f"\n{mood.upper()}:")
        print(advanced.compare(mood, args.k).round(4).to_string(index=False))
    print("\nThese metrics quantify chosen target adherence, not listener mood or accuracy.")


if __name__ == "__main__":
    main()
