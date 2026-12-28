import pandas as pd

from src.recsys.baseline import recommend_popularity


def _toy():
    # counts: item 10 -> 4, item 20 -> 3, item 30 -> 2, item 40 -> 1
    rows = [
        (1, 10), (1, 20),
        (2, 10), (2, 20),
        (3, 10), (3, 20), (3, 30),
        (4, 10), (4, 30), (4, 40),
    ]
    df = pd.DataFrame(rows, columns=["user_id", "item_id"])
    return df, df


def test_popularity_excludes_seen_and_follows_order():
    train, history = _toy()
    recs = recommend_popularity(train, history, k=2)
    assert recs[1] == [30, 40]      # 10 and 20 already seen
    assert recs[2] == [30, 40]
    assert recs[3] == [40]          # 10, 20 and 30 seen
    assert recs[4] == [20]          # 10, 30 and 40 seen
    for r in recs.values():
        assert len(r) == len(set(r)) <= 2