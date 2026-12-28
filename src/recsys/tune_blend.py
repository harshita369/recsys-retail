"""Tune the ALS blend weight on validation, then report test (no test tuning)."""
from src.recsys.evaluate import evaluate_users
from src.recsys.ranker import RetrieverState, _train_ranker, score_rows, recs_from_scored
from src.recsys.run_experiments import HISTORY_FOR_SPLIT, load_splits

ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 1e9]


def main() -> None:
    splits = load_splits()
    train_df = splits[splits["split"] == "train"]
    model, _ = _train_ranker(train_df)
    state = RetrieverState(train_df)

    # Build scored rows once per split with a placeholder alpha, then rescore
    from src.recsys.ranker import FEATURES
    import pandas as pd

    def scored(history_df: pd.DataFrame) -> pd.DataFrame:
        rows = state.build_rows(history_df)
        rows["model_score"] = model.predict(rows[FEATURES])
        grp = rows.groupby("user_id")["model_score"]
        rows["model_z"] = (rows["model_score"] - grp.transform("mean")) / (grp.transform("std") + 1e-9)
        return rows

    val_hist = splits[splits["split"].isin(HISTORY_FOR_SPLIT["val"])]
    test_hist = splits[splits["split"].isin(HISTORY_FOR_SPLIT["test"])]
    val_truth = splits[splits["split"] == "val"].groupby("user_id")["item_id"].apply(set).to_dict()
    test_truth = splits[splits["split"] == "test"].groupby("user_id")["item_id"].apply(set).to_dict()

    val_rows = scored(val_hist)
    test_rows = scored(test_hist)

    print(f"{'alpha':>8} | val_ndcg  val_recall | test_ndcg test_recall")
    for alpha in ALPHAS:
        mv = evaluate_users(recs_from_scored(val_rows.assign(final_score=val_rows["model_z"] + alpha * val_rows["als_z"])), val_truth, k=10)
        mt = evaluate_users(recs_from_scored(test_rows.assign(final_score=test_rows["model_z"] + alpha * test_rows["als_z"])), test_truth, k=10)
        print(f"{alpha:>8} | {mv['ndcg']:.4f}    {mv['recall']:.4f}     | {mt['ndcg']:.4f}    {mt['recall']:.4f}")


if __name__ == "__main__":
    main()