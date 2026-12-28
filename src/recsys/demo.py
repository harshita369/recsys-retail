"""Inspect top-10 recommendations for a user with real movie titles."""
import sys
from pathlib import Path

import pandas as pd

from src.recsys.ranker import ALPHA_ALS, RetrieverState, _train_ranker, score_rows
from src.recsys.run_experiments import load_splits

ROOT = Path(__file__).resolve().parents[2]
MOVIES_PATH = ROOT / "data" / "raw" / "ml-latest-small" / "movies.csv"


def main() -> None:
    splits = load_splits()
    movies = pd.read_csv(MOVIES_PATH)
    title = dict(zip(movies["movieId"], movies["title"]))
    genres = dict(zip(movies["movieId"], movies["genres"]))

    test = splits[splits["split"] == "test"]
    if len(sys.argv) > 1:
        user_id = int(sys.argv[1])
    else:
        user_id = int(test.sample(1, random_state=7)["user_id"].iloc[0])

    hist_splits = splits[splits["split"].isin(["train", "val"])]
    hist = hist_splits[hist_splits["user_id"] == user_id].sort_values("ts")
    target_rows = test[test["user_id"] == user_id]
    target = int(target_rows["item_id"].iloc[0]) if len(target_rows) else None

    print(f"\n=== User {user_id} ===")
    print(f"History: {len(hist)} liked movies (last 10 shown):")
    for it in hist["item_id"].tail(10):
        print(f"  - {title.get(it, it)}  [{genres.get(it, '')}]")
    if target is not None:
        print(f"\nHeld-out next movie (target): {title.get(target, target)}  [{genres.get(target, '')}]")

    train = splits[splits["split"] == "train"]
    model, _ = _train_ranker(train)
    state = RetrieverState(train)
    rows = score_rows(model, state, hist_splits, alpha=ALPHA_ALS)

    user_rows = (rows[rows["user_id"] == user_id]
                 .sort_values("final_score", ascending=False)
                 .head(10))

    print("\nTop-10 recommendations:")
    print(f"{'#':>2}  {'title':<48} {'final':>7} {'model_z':>8} {'als_z':>7}  genres")
    for rank, (_, r) in enumerate(user_rows.iterrows(), start=1):
        it = int(r["item_id"])
        mark = "  <-- HIT (held-out)" if it == target else ""
        print(f"{rank:>2}  {title.get(it, str(it))[:48]:<48} "
              f"{r['final_score']:>7.3f} {r['model_z']:>8.3f} {r['als_z']:>7.3f}  "
              f"{genres.get(it, '')}{mark}")

    seen = set(hist["item_id"])
    recs = set(user_rows["item_id"].tolist())
    assert recs.isdisjoint(seen), "BUG: recommended an already-seen movie!"
    print("\nSanity: no already-seen movie recommended ✓")
    if target is not None:
        hit = target in recs
        print(f"Target in top-10: {'YES' if hit else 'no'}")
        print("(Individual hits are expected to be rare: overall recall@10 ≈ 0.086)")


if __name__ == "__main__":
    main()