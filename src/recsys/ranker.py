"""Phase 9b: two-stage recommender — ALS/item-CF candidates + LGBMRanker + ALS blend (v4)."""
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.recsys.cf import _build_user_item

ROOT = Path(__file__).resolve().parents[2]
MOVIES_PATH = ROOT / "data" / "raw" / "ml-latest-small" / "movies.csv"

N_ALS_CAND = 100
N_CF_CAND = 50
ALPHA_ALS = 1.0   # blend weight, tuned on validation (see tune_blend.py)

FEATURES = [
    "als_score", "cf_score", "als_z", "cf_z",
    "rrf_als", "rrf_cf", "log_popularity",
    "days_since_last_item", "user_n_interactions", "genre_sim",
]


@lru_cache(maxsize=1)
def _genre_vectors():
    movies = pd.read_csv(MOVIES_PATH)
    movies["genres"] = movies["genres"].fillna("").str.split("|")
    all_genres = sorted({g for gs in movies["genres"] for g in gs if g != "(no genres listed)"})
    gidx = {g: i for i, g in enumerate(all_genres)}
    item_genre = {}
    for mid, gs in zip(movies["movieId"], movies["genres"]):
        vec = np.zeros(len(all_genres), dtype=np.float32)
        for g in gs:
            if g in gidx:
                vec[gidx[g]] = 1.0
        item_genre[int(mid)] = vec
    return item_genre, len(all_genres)


class RetrieverState:
    def __init__(self, fit_df: pd.DataFrame):
        self.fit_df = fit_df
        mat, users, items, u2i, i2i = _build_user_item(fit_df)
        self.mat, self.users, self.items, self.u2i, self.i2i = mat, users, items, u2i, i2i

        norms = np.sqrt(np.asarray(mat.power(2).sum(axis=0)).ravel())
        inv = np.where(norms > 0, 1.0 / np.maximum(norms, 1e-12), 0.0)
        normed = mat.multiply(inv[np.newaxis, :]).tocsr()
        self.sim = (normed.T @ normed).toarray().astype(np.float32)
        np.fill_diagonal(self.sim, 0.0)

        from implicit.als import AlternatingLeastSquares
        model = AlternatingLeastSquares(
            factors=64, regularization=0.05, iterations=15, random_state=42
        )
        model.fit(mat)
        self.als_scores = (model.user_factors @ model.item_factors.T).astype(np.float32)
        self.cf_scores = np.asarray(mat @ self.sim, dtype=np.float32)

        self.popularity = fit_df.groupby("item_id").size()
        max_ts = fit_df["ts"].max()
        self.days_since = ((max_ts - fit_df.groupby("item_id")["ts"].max()).dt.days).astype(np.float32)
        self.item_genre, self.n_genres = _genre_vectors()

    def _user_genre_profile(self, items) -> np.ndarray:
        vecs = [self.item_genre[i] for i in items if i in self.item_genre]
        if not vecs:
            return np.zeros(self.n_genres, dtype=np.float32)
        return np.mean(vecs, axis=0).astype(np.float32)

    def build_rows(self, history_df: pd.DataFrame,
                   targets: Optional[Dict[int, int]] = None) -> pd.DataFrame:
        seen_by_user = history_df.groupby("user_id")["item_id"].apply(set).to_dict()
        rows = []

        for user in sorted(history_df["user_id"].unique()):
            if user not in self.u2i:
                continue
            seen = seen_by_user[user]
            seen_idx = {self.i2i[i] for i in seen if i in self.i2i}
            ui = self.u2i[user]

            als = self.als_scores[ui].copy()
            cf = self.cf_scores[ui].copy()
            for j in seen_idx:
                als[j] = -np.inf
                cf[j] = -np.inf

            als_order = np.argsort(-als)
            cf_order = np.argsort(-cf)
            als_rank = np.empty(len(als), dtype=np.int32)
            cf_rank = np.empty(len(cf), dtype=np.int32)
            als_rank[als_order] = np.arange(len(als))
            cf_rank[cf_order] = np.arange(len(cf))

            cand_idx = list(dict.fromkeys(
                list(als_order[:N_ALS_CAND]) + list(cf_order[:N_CF_CAND])
            ))
            cand_idx = [j for j in cand_idx if j not in seen_idx]

            target = targets.get(user) if targets is not None else None
            if target is not None and target in self.i2i:
                tj = self.i2i[target]
                if tj not in cand_idx:
                    cand_idx.append(tj)

            prof = self._user_genre_profile(seen)
            prof_norm = float(np.linalg.norm(prof))

            raw_als = np.nan_to_num(
                np.array([als[j] for j in cand_idx], dtype=np.float32), neginf=-1e6)
            raw_cf = np.nan_to_num(
                np.array([cf[j] for j in cand_idx], dtype=np.float32), neginf=-1e6)
            als_z = (raw_als - raw_als.mean()) / (raw_als.std() + 1e-9)
            cf_z = (raw_cf - raw_cf.mean()) / (raw_cf.std() + 1e-9)

            for k_i, j in enumerate(cand_idx):
                item = self.items[j]
                gvec = self.item_genre.get(item)
                if gvec is not None and prof_norm > 0:
                    gnorm = float(np.linalg.norm(gvec))
                    gsim = float(np.dot(prof, gvec) / (prof_norm * gnorm)) if gnorm > 0 else 0.0
                else:
                    gsim = 0.0

                rows.append({
                    "user_id": user,
                    "item_id": item,
                    "als_score": float(raw_als[k_i]),
                    "cf_score": float(raw_cf[k_i]),
                    "als_z": float(als_z[k_i]),
                    "cf_z": float(cf_z[k_i]),
                    "rrf_als": 1.0 / (int(als_rank[j]) + 1),
                    "rrf_cf": 1.0 / (int(cf_rank[j]) + 1),
                    "log_popularity": float(np.log1p(float(self.popularity.get(item, 0)))),
                    "days_since_last_item": float(self.days_since.get(item, 9999.0)),
                    "user_n_interactions": int(len(seen)),
                    "genre_sim": gsim,
                    "label": int(target is not None and item == target) if targets is not None else np.nan,
                })

        df_rows = pd.DataFrame(rows)
        if targets is not None and len(df_rows):
            has_pos = df_rows.groupby("user_id")["label"].transform("max")
            df_rows = df_rows[has_pos == 1].reset_index(drop=True)
        return df_rows


def _make_inner_split(train_df: pd.DataFrame):
    df = train_df.sort_values(["user_id", "ts", "item_id"]).reset_index(drop=True)
    from_end = df.groupby("user_id").cumcount(ascending=False)
    targets = df[from_end == 0].set_index("user_id")["item_id"].to_dict()
    inner_history = df[from_end != 0].reset_index(drop=True)
    return inner_history, targets


def _train_ranker(train_df: pd.DataFrame):
    inner_hist, inner_targets = _make_inner_split(train_df)
    state_inner = RetrieverState(inner_hist)
    train_rows = state_inner.build_rows(inner_hist, targets=inner_targets)
    train_rows = train_rows.sort_values(["user_id"]).reset_index(drop=True)
    groups = train_rows.groupby("user_id", sort=True).size().to_numpy()

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(train_rows[FEATURES], train_rows["label"].astype(int), group=groups)
    return model, train_rows


def score_rows(model, state: RetrieverState, history_df: pd.DataFrame,
               alpha: float) -> pd.DataFrame:
    """Attach model score, within-user normalized score, and ALS blend."""
    rows = state.build_rows(history_df)
    rows["model_score"] = model.predict(rows[FEATURES])
    grp = rows.groupby("user_id")["model_score"]
    rows["model_z"] = (rows["model_score"] - grp.transform("mean")) / (grp.transform("std") + 1e-9)
    rows["final_score"] = rows["model_z"] + alpha * rows["als_z"]
    return rows


def recs_from_scored(rows: pd.DataFrame, k: int = 10) -> Dict[int, List[int]]:
    recs: Dict[int, List[int]] = {}
    for user, grp in rows.groupby("user_id"):
        top = grp.sort_values("final_score", ascending=False).head(k)
        recs[int(user)] = top["item_id"].astype(int).tolist()
    return recs


def recommend_ranker(train_df: pd.DataFrame, history_df: pd.DataFrame,
                     k: int = 10, alpha: float = ALPHA_ALS) -> Dict[int, List[int]]:
    model, train_rows = _train_ranker(train_df)
    state = RetrieverState(train_df)
    rows = score_rows(model, state, history_df, alpha)
    print(f"Ranker trained on {len(train_rows):,} rows, "
          f"{int(train_rows['label'].sum()):,} positives; alpha={alpha}")
    return recs_from_scored(rows, k)