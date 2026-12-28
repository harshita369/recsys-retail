"""Query similar movies by title using item-item CF + genre similarity."""
import sys
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd

from src.recsys.cf import _build_user_item
from src.recsys.ranker import _genre_vectors
from src.recsys.run_experiments import load_splits

ROOT = Path(__file__).resolve().parents[2]
MOVIES_PATH = ROOT / "data" / "raw" / "ml-latest-small" / "movies.csv"
GENRE_WEIGHT = 0.15
SHRINK = 3.0
MIN_SUPPORT = 5


def resolve_movie(query: str, movies: pd.DataFrame):
    q = query.strip().lower()
    titles = movies["title"].str.lower()
    sub = movies[titles.str.contains(q, regex=False)]
    if len(sub):
        row = sub.assign(_len=sub["title"].str.len()).sort_values("_len").iloc[0]
        return int(row["movieId"]), row["title"], sub["title"].tolist()[:5]
    by_lower = dict(zip(titles, movies["title"]))
    close = get_close_matches(q, list(by_lower), n=5, cutoff=0.5)
    if not close:
        return None, None, []
    orig = [by_lower[c] for c in close]
    row = movies[titles == close[0]].iloc[0]
    return int(row["movieId"]), row["title"], orig


def main() -> None:
    query = " ".join(sys.argv[1:]) or "Matrix"
    movies = pd.read_csv(MOVIES_PATH)
    title = dict(zip(movies["movieId"], movies["title"]))
    genres = dict(zip(movies["movieId"], movies["genres"]))

    mid, matched, suggestions = resolve_movie(query, movies)
    if mid is None:
        print(f"No movie matched '{query}'. Try another title.")
        return
    print(f"\nQuery: '{query}' -> matched: {matched}  [{genres.get(mid, '')}]")
    if suggestions:
        print("Other matches:", ", ".join(suggestions))

    splits = load_splits()
    train = splits[splits["split"] == "train"]
    mat, users, items, u2i, i2i = _build_user_item(train)
    popularity = train.groupby("item_id").size().to_dict()

    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=0)).ravel())
    inv = np.where(norms > 0, 1.0 / np.maximum(norms, 1e-12), 0.0)
    normed = mat.multiply(inv[np.newaxis, :]).tocsr()
    sim = (normed.T @ normed).toarray().astype(np.float32)
    np.fill_diagonal(sim, 0.0)

    item_genre, _ = _genre_vectors()
    target_vec = item_genre.get(mid)
    tn = float(np.linalg.norm(target_vec)) if target_vec is not None else 0.0

    def genre_sim(it: int) -> float:
        if target_vec is None or tn == 0:
            return 0.0
        v = item_genre.get(it)
        if v is None:
            return 0.0
        vn = float(np.linalg.norm(v))
        return 0.0 if vn == 0 else float(np.dot(target_vec, v) / (tn * vn))

    if mid in i2i and int(popularity.get(mid, 0)) >= MIN_SUPPORT:
        tj = i2i[mid]
        cf_row = sim[tj]
        common = (mat.T @ mat[:, tj]).toarray().ravel()  # users who liked both
        print(f"(Source movie has {int(popularity.get(mid, 0))} training interactions)")
        cands = []
        for j, it in enumerate(items):
            if it == mid:
                continue
            cf = float(cf_row[j])
            co = float(common[j])
            cf_shrunk = cf * (co / (co + SHRINK)) if co > 0 else 0.0
            gs = genre_sim(it)
            cands.append((it, cf_shrunk, gs, cf_shrunk + GENRE_WEIGHT * gs,
                          int(popularity.get(it, 0))))
    else:
        print("(Source movie has too few training interactions — using genre + popularity fallback.)")
        cands = []
        for it in item_genre:
            if it == mid:
                continue
            gs = genre_sim(it)
            pop = int(popularity.get(it, 0))
            score = gs + 0.05 * float(np.log1p(pop))
            cands.append((it, 0.0, gs, score, pop))

    cands.sort(key=lambda x: x[3], reverse=True)
    print(f"\n{'#':>2}  {'similar movie':<52} {'score':>6} {'cf':>6} {'genre':>5}  genres")
    for rank, (it, cf, gs, score, pop) in enumerate(cands[:10], start=1):
        print(f"{rank:>2}  {title.get(it, str(it))[:52]:<52} "
              f"{score:>6.3f} {cf:>6.3f} {gs:>5.2f}  {genres.get(it, '')}")


if __name__ == "__main__":
    main()