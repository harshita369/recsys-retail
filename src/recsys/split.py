"""Phase 5: load MovieLens ratings, convert to implicit positives,
and create a leakage-safe temporal leave-last-out split per user.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "ml-latest-small"
PROCESSED_DIR = ROOT / "data" / "processed"

MIN_RATING = 4          # rating >= 4 counts as a positive interaction
MIN_INTERACTIONS = 3    # need >= 3 positives for train/val/test


def load_ratings(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    ratings = pd.read_csv(raw_dir / "ratings.csv")
    ratings = ratings.rename(
        columns={"userId": "user_id", "movieId": "item_id", "timestamp": "ts"}
    )
    ratings["ts"] = pd.to_datetime(ratings["ts"], unit="s")
    return ratings


def make_implicit(ratings: pd.DataFrame, min_rating: int = MIN_RATING) -> pd.DataFrame:
    """Keep positives only; dedupe (user, item) keeping the latest interaction."""
    pos = ratings[ratings["rating"] >= min_rating][["user_id", "item_id", "ts"]].copy()
    pos = pos.sort_values("ts").drop_duplicates(["user_id", "item_id"], keep="last")
    return pos.reset_index(drop=True)


def temporal_split(interactions: pd.DataFrame,
                   min_interactions: int = MIN_INTERACTIONS) -> pd.DataFrame:
    """Per user: last -> test, second-to-last -> val, everything else -> train."""
    df = interactions.sort_values(["user_id", "ts", "item_id"]).reset_index(drop=True)

    counts = df.groupby("user_id").size()
    keep_users = counts[counts >= min_interactions].index
    df = df[df["user_id"].isin(keep_users)].copy()

    # 0 = newest interaction for that user, 1 = second newest, ...
    pos = df.groupby("user_id").cumcount(ascending=False)

    split = pd.Series("train", index=df.index, dtype="object")
    split[pos == 1] = "val"
    split[pos == 0] = "test"
    df["split"] = split
    return df[["user_id", "item_id", "ts", "split"]]


def validate(splits: pd.DataFrame) -> None:
    """Sanity checks that must pass before we trust any numbers later."""
    per_user = splits.groupby(["user_id", "split"]).size().unstack(fill_value=0)
    assert (per_user["val"] == 1).all(), "every user must have exactly 1 val item"
    assert (per_user["test"] == 1).all(), "every user must have exactly 1 test item"
    assert (per_user["train"] >= 1).all(), "every user needs train history"

    # no (user, item) pair may appear in more than one split
    dup = splits.duplicated(["user_id", "item_id"]).any()
    assert not dup, "same (user, item) appears in multiple splits"

    # time ordering: max train ts <= val ts <= test ts per user
    order = splits.groupby(["user_id", "split"])["ts"].max().unstack()
    assert (order["train"] <= order["val"]).all(), "train overlaps val in time"
    assert (order["val"] <= order["test"]).all(), "val overlaps test in time"
    print("All sanity checks passed.")


def main() -> None:
    ratings = load_ratings()
    positives = make_implicit(ratings)
    splits = temporal_split(positives)
    validate(splits)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "splits.parquet"
    splits.to_parquet(out_path, index=False)

    print(f"\nRaw ratings:      {len(ratings):,}")
    print(f"Positives:        {len(positives):,}")
    print(f"Kept interactions:{len(splits):,}")
    print(f"Kept users:       {splits['user_id'].nunique():,}")
    print(f"Items:            {splits['item_id'].nunique():,}")
    print("\nInteractions per split:")
    print(splits["split"].value_counts())
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()