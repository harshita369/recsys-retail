"""Phase 6: ranking metrics for top-k recommendation evaluation."""
import math
from typing import Dict, Iterable, List


def recall_at_k(recommended: List[int], relevant: Iterable[int], k: int) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: List[int], relevant: Iterable[int], k: int) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(recommended: List[int], relevant: Iterable[int], k: int) -> float:
    relevant = set(relevant)
    if not relevant or k <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for i, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / i
    return precision_sum / min(len(relevant), k)


def evaluate_users(recs_by_user: Dict[int, List[int]],
                   truth_by_user: Dict[int, Iterable[int]],
                   k: int = 10) -> Dict[str, float]:
    """Average the three metrics over users with recommendations and ground truth."""
    # Convert to sets once, so one-time iterables are not used up
    truth = {u: set(items) for u, items in truth_by_user.items() if u in recs_by_user}
    users = [u for u, items in truth.items() if items]
    if not users:
        return {"recall": 0.0, "ndcg": 0.0, "map": 0.0, "n_users": 0}

    n = len(users)
    recall = sum(recall_at_k(recs_by_user[u], truth[u], k) for u in users) / n
    ndcg = sum(ndcg_at_k(recs_by_user[u], truth[u], k) for u in users) / n
    mp = sum(map_at_k(recs_by_user[u], truth[u], k) for u in users) / n
    return {"recall": recall, "ndcg": ndcg, "map": mp, "n_users": n}