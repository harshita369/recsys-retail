"""Phase 8: collaborative filtering — item-item cosine CF and matrix factorization."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse


def _build_user_item(df: pd.DataFrame):
    users = sorted(df["user_id"].unique())
    items = sorted(df["item_id"].unique())
    u2i = {u: i for i, u in enumerate(users)}
    i2i = {it: j for j, it in enumerate(items)}
    rows = df["user_id"].map(u2i).to_numpy()
    cols = df["item_id"].map(i2i).to_numpy()
    data = np.ones(len(df), dtype=np.float32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
    return mat, users, items, u2i, i2i


def _top_k(scores: np.ndarray, items: List[int], i2i: Dict[int, int],
           seen: set, k: int) -> List[int]:
    scores = scores.copy()
    seen_idx = [i2i[it] for it in seen if it in i2i]
    if seen_idx:
        scores[seen_idx] = -np.inf
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [items[j] for j in top]


def mf_backend() -> str:
    try:
        import implicit  # noqa: F401
        return "als"
    except ImportError:
        return "svd"


def recommend_item_cf(train_df: pd.DataFrame, history_df: pd.DataFrame,
                      k: int = 10) -> Dict[int, List[int]]:
    mat, users, items, u2i, i2i = _build_user_item(train_df)

    # cosine similarity between item columns
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=0)).ravel())
    inv = np.where(norms > 0, 1.0 / np.maximum(norms, 1e-12), 0.0)
    normed = mat.multiply(inv[np.newaxis, :]).tocsr()
    sim = (normed.T @ normed).toarray().astype(np.float32)
    np.fill_diagonal(sim, 0.0)

    seen_by_user = history_df.groupby("user_id")["item_id"].apply(set).to_dict()
    recs: Dict[int, List[int]] = {}
    for user in sorted(history_df["user_id"].unique()):
        seen = seen_by_user[user]
        if user not in u2i:
            recs[user] = []
            continue
        scores = np.asarray(mat[u2i[user]] @ sim).ravel()
        recs[user] = _top_k(scores, items, i2i, seen, k)
    return recs


def _recommend_mf_raw(train_df: pd.DataFrame, history_df: pd.DataFrame,
                 k: int = 10, factors: int = 64, seed: int = 42) -> Dict[int, List[int]]:
    mat, users, items, u2i, i2i = _build_user_item(train_df)

    try:
        from implicit.als import AlternatingLeastSquares
        model = AlternatingLeastSquares(
            factors=factors, regularization=0.05, iterations=15, random_state=seed
        )
        model.fit(mat)
        user_factors = model.user_factors
        item_factors = model.item_factors
    except ImportError:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=factors, random_state=seed)
        user_factors = svd.fit_transform(mat)
        item_factors = svd.components_.T

    scores_matrix = user_factors @ item_factors.T
    seen_by_user = history_df.groupby("user_id")["item_id"].apply(set).to_dict()

    recs: Dict[int, List[int]] = {}
    for user in sorted(history_df["user_id"].unique()):
        seen = seen_by_user[user]
        if user not in u2i:
            recs[user] = []
            continue
        recs[user] = _top_k(scores_matrix[u2i[user]], items, i2i, seen, k)
    return recs

def recommend_mf(train_df, history_df, k=10, **kwargs):
    """MF recommendations with already-seen items removed."""
    recs = _recommend_mf_raw(train_df, history_df, k, **kwargs)
    seen = history_df.groupby("user_id")["item_id"].apply(set).to_dict()
    return {
        user: [int(item) for item in items if item not in seen.get(user, set())][:k]
        for user, items in recs.items()
    }