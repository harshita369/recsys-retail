import pandas as pd

from src.recsys.cf import recommend_item_cf, recommend_mf


def _toy():
    # u1: a,b ; u2: a,b,c ; u3: c,d
    rows = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 3), (3, 4)]
    return pd.DataFrame(rows, columns=["user_id", "item_id"])


def test_item_cf_prefers_cooccurring_item():
    df = _toy()
    recs = recommend_item_cf(df, df, k=2)
    assert recs[1][0] == 3          # item 3 co-occurs with 1 and 2 via user 2
    assert 1 not in recs[1] and 2 not in recs[1]
    for r in recs.values():
        assert len(r) == len(set(r)) == 2


def test_mf_returns_k_unseen_items():
    df = _toy()
    recs = recommend_mf(df, df, k=2, factors=2)
    for user, r in recs.items():
        seen = set(df[df["user_id"] == user]["item_id"])
        assert len(r) <= 2
        assert seen.isdisjoint(r)