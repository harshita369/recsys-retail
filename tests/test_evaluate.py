import math
from src.recsys.evaluate import recall_at_k, ndcg_at_k, map_at_k, evaluate_users


def test_recall_full_and_partial():
    recs = [1, 2, 3, 4, 5]
    truth = {2, 4}
    assert recall_at_k(recs, truth, 5) == 1.0
    assert recall_at_k(recs, truth, 2) == 0.5


def test_ndcg_values():
    recs = [1, 2, 3, 4, 5]
    truth = {2, 4}
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1.0 + 1 / math.log2(3)
    assert math.isclose(ndcg_at_k(recs, truth, 5), dcg / idcg, rel_tol=1e-9)

    dcg2 = 1 / math.log2(3)
    assert math.isclose(ndcg_at_k(recs, truth, 2), dcg2 / idcg, rel_tol=1e-9)


def test_map_values():
    recs = [1, 2, 3, 4, 5]
    truth = {2, 4}
    assert math.isclose(map_at_k(recs, truth, 5), (0.5 + 0.5) / 2, rel_tol=1e-9)
    assert math.isclose(map_at_k(recs, truth, 2), 0.5 / 2, rel_tol=1e-9)


def test_empty_truth_returns_zero():
    assert recall_at_k([1, 2], set(), 5) == 0.0
    assert ndcg_at_k([1, 2], set(), 5) == 0.0
    assert map_at_k([1, 2], set(), 5) == 0.0


def test_evaluate_users_averages():
    recs = {1: [1, 2, 3], 2: [4, 5, 6]}
    truth = {1: {2}, 2: {1}}
    out = evaluate_users(recs, truth, k=3)
    assert out["n_users"] == 2
    assert math.isclose(out["recall"], 0.5)