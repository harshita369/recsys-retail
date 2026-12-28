import pandas as pd

from src.recsys.ranker import _make_inner_split


def test_inner_split_holds_out_last_item_per_user():
    df = pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2],
        "item_id": [10, 11, 12, 20, 21],
        "ts": pd.to_datetime([
            "2020-01-01", "2020-02-01", "2020-03-01",
            "2020-01-05", "2020-04-05",
        ]),
    })
    hist, targets = _make_inner_split(df)
    assert targets == {1: 12, 2: 21}
    assert len(hist) == 3
    assert 12 not in hist["item_id"].values
    assert 21 not in hist["item_id"].values