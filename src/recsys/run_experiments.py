"""Run models on the temporal splits and log metrics to reports/results.csv."""
from pathlib import Path
from typing import Callable, Dict, List
from src.recsys.ranker import recommend_ranker
import pandas as pd

from src.recsys.baseline import recommend_popularity
from src.recsys.cf import mf_backend, recommend_item_cf, recommend_mf
from src.recsys.evaluate import evaluate_users

ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = ROOT / "data" / "processed" / "splits.parquet"
RESULTS_PATH = ROOT / "reports" / "results.csv"

# what interactions a model/user is allowed to "know" when predicting a split
HISTORY_FOR_SPLIT = {
    "val": ["train"],
    "test": ["train", "val"],
}

RecommendFn = Callable[[pd.DataFrame, pd.DataFrame, int], Dict[int, List[int]]]


def load_splits() -> pd.DataFrame:
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"{SPLITS_PATH} not found. Run `python -m src.recsys.split` first."
        )
    return pd.read_parquet(SPLITS_PATH)


def run_model(
    name: str,
    recommend_fn: RecommendFn,
    splits: pd.DataFrame,
    split_name: str,
    k: int = 10,
) -> dict:
    train_df = splits[splits["split"] == "train"]
    history_df = splits[splits["split"].isin(HISTORY_FOR_SPLIT[split_name])]
    target_df = splits[splits["split"] == split_name]

    recs = recommend_fn(train_df, history_df, k)
    truth = target_df.groupby("user_id")["item_id"].apply(set).to_dict()

    metrics = evaluate_users(recs, truth, k=k)
    row = {
        "model": name,
        "split": split_name,
        "k": k,
        "recall": round(metrics["recall"], 4),
        "ndcg": round(metrics["ndcg"], 4),
        "map": round(metrics["map"], 4),
        "n_users": metrics["n_users"],
    }
    print(row)
    return row


def log_results(rows: List[dict]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if RESULTS_PATH.exists():
        old = pd.read_csv(RESULTS_PATH)
        combined = pd.concat([old, new], ignore_index=True)
        combined = combined.drop_duplicates(["model", "split", "k"], keep="last")
    else:
        combined = new
    combined = combined.sort_values(["split", "ndcg"], ascending=[True, False])
    combined.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved results -> {RESULTS_PATH}")
    print(combined.to_string(index=False))


def main() -> None:
    splits = load_splits()
    models = [
        ("popularity", recommend_popularity),
        ("item_cf", recommend_item_cf),
        (f"mf_{mf_backend()}", recommend_mf),
        ("ranker_lgbm_v2", recommend_ranker),
    ]
    rows = []
    for name, fn in models:
        for split_name in ("val", "test"):
            rows.append(run_model(name, fn, splits, split_name, k=10))
    log_results(rows)


if __name__ == "__main__":
    main()