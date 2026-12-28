"""Phase 7: popularity baseline recommender."""
from typing import Dict, List

import pandas as pd


def popularity_scores(train_df: pd.DataFrame) -> pd.Series:
    """Interaction count per item, most popular first."""
    return train_df.groupby("item_id").size().sort_values(ascending=False)


def recommend_popularity(
    train_df: pd.DataFrame,
    history_df: pd.DataFrame,
    k: int = 10,
) -> Dict[int, List[int]]:
    """
    For every user, recommend the k most popular training items
    that are not already in that user's history.
    """
    ranked_items = popularity_scores(train_df).index.tolist()
    seen_by_user: Dict[int, set] = (
        history_df.groupby("user_id")["item_id"].apply(set).to_dict()
    )

    recs: Dict[int, List[int]] = {}
    for user in sorted(history_df["user_id"].unique()):
        seen = seen_by_user.get(user, set())
        picks = []
        for item in ranked_items:
            if item in seen:
                continue
            picks.append(item)
            if len(picks) == k:
                break
        recs[user] = picks
    return recs