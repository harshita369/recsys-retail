# Two-Stage Hybrid Recommender (MovieLens)

Implicit-feedback top-10 recommender built as a progression from popularity → collaborative
filtering → matrix factorization → LightGBM LambdaRank reranker with an ALS score blend.

**Headline result (temporal held-out test, 608 users):** NDCG@10 **0.0438** — **+104%** over a
popularity baseline — at **8.55% recall@10**.

## Problem setup

- **Data:** MovieLens `ml-latest-small` (`ratings.csv`, `movies.csv`).
- **Implicit feedback:** ratings ≥ 4 treated as positive interactions; duplicates per (user, item)
  kept once (latest).
- **Leakage-safe temporal split** per user: newest interaction → **test**, second newest →
  **validation**, earlier → **train**
  (47,363 / 608 / 608 interactions; 608 users; 6,298 items).
- **Evaluation:** Recall@10, NDCG@10, MAP@10 on the held-out item.
  Validation is used for model selection; test is reported once.

## Architecture

```
splits.parquet (temporal train/val/test)
        │
        ▼
Stage 1 — candidate generation (top 150 per user)
        ALS (implicit, 64 factors) top-100  ∪  item-item cosine CF top-50
        │
        ▼
Stage 2 — LightGBM LambdaRank reranker (10 features)
        als_score, cf_score, als_z, cf_z, rrf_als, rrf_cf,
        log_popularity, days_since_last_item, user_n_interactions, genre_sim
        trained on a leakage-safe inner holdout (each user's last TRAIN item),
        with retrievers refit excluding that holdout
        │
        ▼
final_score = model_z + α · als_z      (α chosen on validation = 1.0)
        │
        ▼
top-10 recommendations
```

## Results

### Test split (n = 608 users, k = 10)

| Model | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|
| Popularity | 0.0395 | 0.0215 | 0.0158 |
| Item-item CF | 0.0576 | 0.0257 | 0.0161 |
| MF-ALS | 0.0789 | 0.0401 | 0.0286 |
| Ranker v1 (binary LGBM, raw ranks) | 0.0658 | 0.0298 | 0.0190 |
| Ranker v2 (lambdarank, normalized features) | 0.0641 | 0.0312 | 0.0215 |
| Ranker v3 (dropped unretrieved targets — rejected) | 0.0576 | 0.0262 | 0.0171 |
| **Ranker blend v4 (α = 1.0)** | **0.0855** | **0.0438** | **0.0315** |

Validation NDCG@10: popularity 0.0188 → item-CF 0.0336 → MF-ALS 0.0410 → **blend 0.0450**.

### Blend weight selected on validation

| α | val NDCG@10 | test NDCG@10 |
|---|---|---|
| 0.0 (ranker only) | 0.0347 | 0.0312 |
| 0.5 | 0.0433 | 0.0415 |
| **1.0** | **0.0450** | **0.0438** |
| 2.0 | 0.0444 | 0.0400 |
| 1e9 (≈ pure ALS) | 0.0410 | 0.0401 |

### Cold-start analysis

| Setting | Metric | Value |
|---|---|---|
| Cold users (20% held out, popularity fallback, n=121) | Recall@10 | 0.0413 |
| Warm users with popularity only (n=487) | Recall@10 | 0.0370 |
| Cold items: test targets unseen in train | — | 35 / 608 users (5.8%) |
| Genre-only content fallback on cold targets | Recall@10 | 0.0000 |
| Random baseline (pool ≈ 3.6k unseen items) | Recall@10 | 0.0028 |

## Key findings

1. **Personalization roughly doubles popularity:** MF-ALS reached 0.0401 test NDCG vs 0.0215 for
   popularity.
2. **A reranker only helps when anchored:** standalone LambdaRank underperformed MF-ALS (0.0312 vs
   0.0401). Blending the reranker score with the within-user ALS score (α tuned on validation)
   lifted test NDCG to **0.0438 (+9.2% over ALS, +104% over popularity)**.
3. **Feature normalization matters:** raw rank features caused v1 to collapse toward the weaker
   item-CF signal; within-user z-scores and reciprocal ranks fixed the ranking objective.
4. **Aggressive candidate filtering hurts on sparse data:** dropping training users whose target
   wasn't retrieved halved positives (263) and degraded NDCG to 0.0262.
5. **Cold start is a real limitation:** cold users fall back to the popularity floor (~4%), and
   genre-only content features recovered 0/35 cold items. Richer content signals are needed.

## Repository layout

```
src/recsys/split.py        temporal leave-last-out split + sanity checks
src/recsys/evaluate.py     recall@k, ndcg@k, map@k + evaluate_users
src/recsys/baseline.py     popularity baseline
src/recsys/cf.py           item-item cosine CF, MF-ALS
src/recsys/ranker.py       two-stage candidate generation + LGBMRanker + blend
src/recsys/tune_blend.py   validation α sweep
src/recsys/cold_start.py   cold-user and cold-item experiments
src/recsys/run_experiments.py  shared harness, writes reports/results.csv
tests/                     9 unit tests (metrics, baseline, CF, inner split)
```

## Reproduce (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# download ml-latest-small into data/raw/ml-latest-small/

$env:OPENBLAS_NUM_THREADS = "1"
python src\recsys\split.py
pytest -v
python -m src.recsys.run_experiments
python -m src.recsys.tune_blend
python -m src.recsys.cold_start
```

Results are written to `reports/results.csv` and `reports/cold_start.csv`.

## Limitations & future work

- Sparse dataset with leave-one-out evaluation; metrics have high variance (608 users, 1 target each).
- Cold items need richer content features (tags, text embeddings, metadata) or a hybrid retrieval path.
- Neural candidate generation (e.g., two-tower model) is untested; classical ALS remains strong here.
- Serving layer (FastAPI + Docker + drift monitoring) is a planned next step.
