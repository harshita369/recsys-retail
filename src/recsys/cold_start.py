"""Phase 10: cold-start experiments — cold users and cold items."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.recsys.baseline import popularity_scores
from src.recsys.evaluate import evaluate_users
from src.recsys.ranker import _genre_vectors
from src.recsys.run_experiments import load_splits

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "reports" / "cold_start.csv"

K = 10
COLD_USER_FRAC = 0.2
SEED = 42


def cold_users_experiment(splits: pd.DataFrame, k: int = K):
    train = splits[splits["split"] == "train"]
    test = splits[splits["split"] == "test"]

    users = sorted(train["user_id"].unique())
    rng = np.random.default_rng(SEED)
    cold = set(rng.choice(users, size=int(COLD_USER_FRAC * len(users)), replace=False).tolist())
    warm = [u for u in users if u not in cold]

    warm_train = train[~train["user_id"].isin(cold)]
    ranked = popularity_scores(warm_train).index.tolist()

    truth_all = test.groupby("user_id")["item_id"].apply(set).to_dict()
    cold_truth = {u: truth_all[u] for u in cold if u in truth_all}
    warm_truth = {u: truth_all[u] for u in warm if u in truth_all}

    cold_recs = {u: ranked[:k] for u in cold}

    seen_by_warm = warm_train.groupby("user_id")["item_id"].apply(set).to_dict()
    warm_recs = {
        u: [it for it in ranked if it not in seen_by_warm.get(u, set())][:k]
        for u in warm
    }

    m_cold = evaluate_users(cold_recs, cold_truth, k=k)
    m_warm = evaluate_users(warm_recs, warm_truth, k=k)
    print(f"[cold users] n={m_cold['n_users']}  popularity fallback: "
          f"recall@{k}={m_cold['recall']:.4f}  ndcg@{k}={m_cold['ndcg']:.4f}")
    print(f"[warm users] n={m_warm['n_users']}  popularity: "
          f"recall@{k}={m_warm['recall']:.4f}  ndcg@{k}={m_warm['ndcg']:.4f}")
    return m_cold, m_warm


def cold_items_experiment(splits: pd.DataFrame, k: int = K):
    train = splits[splits["split"] == "train"]
    test = splits[splits["split"] == "test"]
    history = splits[splits["split"].isin(["train", "val"])]

    item_genre, n_genres = _genre_vectors()
    train_items = set(train["item_id"])

    # full catalog minus items seen in training = cold item pool (no test leakage)
    cold_pool = sorted(set(item_genre.keys()) - train_items)
    cold_targets = test[~test["item_id"].isin(train_items)]
    test_items = set(test["item_id"])

    print(f"[cold items] test items={len(test_items)}, unseen in train="
          f"{len(test_items - train_items)} ({(len(test_items - train_items)) / len(test_items):.1%})")
    print(f"[cold items] users whose test target is cold: {cold_targets['user_id'].nunique()}")
    print(f"[cold items] candidate pool size: {len(cold_pool)}")

    prof_by_user = {}
    for u, grp in history.groupby("user_id"):
        vecs = [item_genre[i] for i in grp["item_id"] if i in item_genre]
        prof_by_user[int(u)] = np.mean(vecs, axis=0) if vecs else np.zeros(n_genres, dtype=np.float32)

    # precompute item genre norms
    item_norm = {it: float(np.linalg.norm(item_genre[it])) for it in cold_pool}

    recs = {}
    for u, target in zip(cold_targets["user_id"], cold_targets["item_id"]):
        u = int(u)
        prof = prof_by_user.get(u, np.zeros(n_genres, dtype=np.float32))
        pn = float(np.linalg.norm(prof))
        scores = []
        for it in cold_pool:
            gv = item_genre[it]
            sim = 0.0 if (pn == 0 or item_norm[it] == 0) else float(np.dot(prof, gv) / (pn * item_norm[it]))
            scores.append((it, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        recs[u] = [it for it, _ in scores[:k]]

    truth = cold_targets.groupby("user_id")["item_id"].apply(set).to_dict()
    m = evaluate_users(recs, truth, k=k)
    random_recall = min(1.0, k / max(len(cold_pool), 1))
    print(f"[cold items] content fallback: recall@{k}={m['recall']:.4f}  ndcg@{k}={m['ndcg']:.4f}"
          f"  (random baseline ~{random_recall:.5f})")
    print("[cold items] pure CF models (item_cf / mf_als) can only score training items "
          "→ 0.0 recall on cold targets by construction.")
    return m, len(cold_pool), cold_targets["user_id"].nunique(), random_recall


def main() -> None:
    splits = load_splits()
    cu_cold, cu_warm = cold_users_experiment(splits)
    ci, n_pool, n_users, rand = cold_items_experiment(splits)

    rows = [
        {"experiment": "cold_users", "model": "popularity_fallback", "metric": "recall@10", "value": round(cu_cold["recall"], 4), "n_users": cu_cold["n_users"]},
        {"experiment": "cold_users", "model": "popularity_fallback", "metric": "ndcg@10", "value": round(cu_cold["ndcg"], 4), "n_users": cu_cold["n_users"]},
        {"experiment": "warm_users", "model": "popularity", "metric": "recall@10", "value": round(cu_warm["recall"], 4), "n_users": cu_warm["n_users"]},
        {"experiment": "warm_users", "model": "popularity", "metric": "ndcg@10", "value": round(cu_warm["ndcg"], 4), "n_users": cu_warm["n_users"]},
        {"experiment": "cold_items", "model": "content_fallback", "metric": "recall@10", "value": round(ci["recall"], 4), "n_users": ci["n_users"]},
        {"experiment": "cold_items", "model": "content_fallback", "metric": "ndcg@10", "value": round(ci["ndcg"], 4), "n_users": ci["n_users"]},
        {"experiment": "cold_items", "model": "random_baseline", "metric": "recall@10", "value": round(rand, 4), "n_users": ci["n_users"]},
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()