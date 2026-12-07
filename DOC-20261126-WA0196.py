"""
Book Recommendation System  (Machine Learning Project)
=======================================================
Dataset : Goodbooks-10k  (10,000 books, ~6M ratings from 53k users)
Models  : 1. Popularity baseline
          2. Content-based filtering (TF-IDF on tags + authors)
          3. Item-based collaborative filtering (cosine similarity)
          4. Matrix factorisation (truncated SVD)
          5. Hybrid (weighted blend of 2-4)
Metrics : RMSE / MAE (rating prediction)
          Precision@K, Recall@K, NDCG@K, Hit-rate@K, Coverage (ranking)

Run:  python book_recommender.py            (downloads data automatically)
In Google Colab just paste this into a cell, or upload it and run it.
"""
import os
import urllib.request
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

# --------------------------------------------------------------------------
# 0. CONFIG
# --------------------------------------------------------------------------
DATA_DIR = "data"
BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
FILES = ["books.csv", "ratings.csv", "book_tags.csv", "tags.csv"]

N_USERS = 10_000        # users sampled (keeps it fast; set None for all 53k)
TEST_FRAC = 0.2         # per-user hold-out fraction
LIKE_THRESHOLD = 4      # rating >= 4 counts as "liked" / relevant
SVD_FACTORS = 50
K = 10                  # top-K for ranking metrics
N_EVAL_USERS = 2_000    # users used for ranking evaluation
SEED = 42
rng = np.random.default_rng(SEED)


def download_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    for f in FILES:
        path = os.path.join(DATA_DIR, f)
        if not os.path.exists(path):
            print(f"Downloading {f} ...")
            urllib.request.urlretrieve(BASE_URL + f, path)


# --------------------------------------------------------------------------
# 1. LOAD + EXPLORE
# --------------------------------------------------------------------------
def load_data():
    books = pd.read_csv(f"{DATA_DIR}/books.csv")
    ratings = pd.read_csv(f"{DATA_DIR}/ratings.csv")
    book_tags = pd.read_csv(f"{DATA_DIR}/book_tags.csv")
    tags = pd.read_csv(f"{DATA_DIR}/tags.csv")
    return books, ratings, book_tags, tags


def explore(ratings, books):
    print("\n=== DATA OVERVIEW ===")
    print(f"Ratings: {len(ratings):,} | Users: {ratings.user_id.nunique():,} "
          f"| Books: {ratings.book_id.nunique():,}")
    density = len(ratings) / (ratings.user_id.nunique() * ratings.book_id.nunique())
    print(f"Matrix density: {density:.2%}  (sparsity {1 - density:.2%})")
    print("Rating distribution (%):")
    print((ratings.rating.value_counts(normalize=True).sort_index() * 100).round(1).to_string())
    print(f"Ratings per user: mean={ratings.groupby('user_id').size().mean():.1f}")
    print(f"Ratings per book: mean={ratings.groupby('book_id').size().mean():.1f}")


# --------------------------------------------------------------------------
# 2. PREPROCESS: sample users, train/test split, sparse matrices
# --------------------------------------------------------------------------
def prepare(ratings, books):
    if N_USERS is not None:
        users = rng.choice(ratings.user_id.unique(), N_USERS, replace=False)
        ratings = ratings[ratings.user_id.isin(users)]
    # re-index users 0..n-1 ; books use book_id-1 (1..10000 -> 0..9999)
    uid_map = {u: i for i, u in enumerate(np.sort(ratings.user_id.unique()))}
    ratings = ratings.assign(u=ratings.user_id.map(uid_map), i=ratings.book_id - 1)

    # per-user random split
    ratings = ratings.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    ratings["rank"] = ratings.groupby("u").cumcount()
    ratings["n"] = ratings.groupby("u")["u"].transform("size")
    is_test = ratings["rank"] < (ratings["n"] * TEST_FRAC).round().clip(lower=1)
    train, test = ratings[~is_test], ratings[is_test]

    n_users, n_items = len(uid_map), len(books)
    R = sp.csr_matrix((train.rating.values.astype(np.float32), (train.u, train.i)),
                      shape=(n_users, n_items))
    print(f"\nTrain ratings: {len(train):,} | Test ratings: {len(test):,} "
          f"| Users: {n_users:,} | Items: {n_items:,}")
    return train, test, R


# --------------------------------------------------------------------------
# 3. MODELS  (each returns a dense score matrix for a batch of users)
# --------------------------------------------------------------------------
class Popularity:
    """Bayesian-average popularity: shrinks rare books toward the global mean."""
    name = "Popularity"

    def fit(self, R, **_):
        counts = np.asarray((R > 0).sum(0)).ravel()
        sums = np.asarray(R.sum(0)).ravel()
        m, C = 50, sums.sum() / max(counts.sum(), 1)
        self.score = (sums + m * C) / (counts + m)
        return self

    def scores(self, R, users):
        return np.tile(self.score, (len(users), 1))


class ContentBased:
    """TF-IDF over tags (count-weighted) + authors; user profile = mean of liked books."""
    name = "Content-based"

    def fit(self, R, books, book_tags, tags, **_):
        tag_names = tags.set_index("tag_id").tag_name
        gid2idx = {g: i for i, g in enumerate(books.goodreads_book_id)}
        bt = book_tags[book_tags.goodreads_book_id.isin(gid2idx)].copy()
        # keep each book's 30 strongest tags to reduce noise
        bt = bt.sort_values("count", ascending=False).groupby("goodreads_book_id").head(30)
        bt["row"] = bt.goodreads_book_id.map(gid2idx)
        tag_ids = {t: j for j, t in enumerate(bt.tag_id.unique())}
        T = sp.csr_matrix((bt["count"].astype(float), (bt.row, bt.tag_id.map(tag_ids))),
                          shape=(len(books), len(tag_ids)))
        T = TfidfTransformer(sublinear_tf=True).fit_transform(T)

        # author tokens (one-hot)
        authors = books.authors.fillna("").str.split(", ")
        a_ids, rows, cols = {}, [], []
        for r, lst in enumerate(authors):
            for a in lst:
                rows.append(r); cols.append(a_ids.setdefault(a, len(a_ids)))
        A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(books), len(a_ids)))
        A = TfidfTransformer().fit_transform(A)

        self.X = normalize(sp.hstack([T, 0.5 * A]).tocsr())   # item feature matrix
        self.tag_names = tag_names
        return self

    def scores(self, R, users):
        liked = (R[users] >= LIKE_THRESHOLD).astype(np.float32)
        profile = normalize(liked @ self.X)                   # users x features
        return (profile @ self.X.T).toarray()

    def similar_items(self, idx, n=10):
        sims = (self.X[idx] @ self.X.T).toarray().ravel()
        sims[idx] = -1
        return np.argsort(-sims)[:n]


class ItemCF:
    """Item-based CF: cosine similarity between mean-centred item rating vectors."""
    name = "Item-CF"

    def fit(self, R, **_):
        Rc = R.copy().astype(np.float32)
        user_mean = np.asarray(Rc.sum(1)).ravel() / np.maximum(np.diff(Rc.indptr), 1)
        Rc.data -= np.repeat(user_mean, np.diff(Rc.indptr))   # centre by user mean
        Xn = normalize(Rc.tocsc(), axis=0)                    # unit-length item columns
        S = (Xn.T @ Xn).toarray().astype(np.float32)
        np.fill_diagonal(S, 0)
        # keep only top-50 neighbours per item (denoise + speed)
        k = 50
        thresh = -np.partition(-S, k, axis=1)[:, k][:, None]
        S[S < thresh] = 0
        self.S = np.maximum(S, 0)
        return self

    def scores(self, R, users):
        liked = (R[users] >= LIKE_THRESHOLD).astype(np.float32)
        return np.asarray(liked @ self.S)


class SVDMF:
    """Matrix factorisation via truncated SVD on user-mean-centred ratings."""
    name = "SVD"

    def fit(self, R, k=SVD_FACTORS, **_):
        R = R.astype(np.float32)
        nnz = np.diff(R.indptr)
        self.user_mean = np.asarray(R.sum(1)).ravel() / np.maximum(nnz, 1)
        Rc = R.copy()
        Rc.data -= np.repeat(self.user_mean, nnz)
        U, s, Vt = svds(Rc, k=k, random_state=SEED)
        self.P = U * np.sqrt(s)                # user factors
        self.Q = Vt.T * np.sqrt(s)             # item factors
        return self

    def predict_ratings(self, users):
        return self.user_mean[users][:, None] + self.P[users] @ self.Q.T

    def scores(self, R, users):
        return self.predict_ratings(users)


class Hybrid:
    """Weighted blend of min-max-normalised model scores."""
    name = "Hybrid"

    def __init__(self, models, weights):
        self.models, self.weights = models, weights

    def scores(self, R, users):
        out = 0
        for m, w in zip(self.models, self.weights):
            s = m.scores(R, users)
            lo, hi = s.min(1, keepdims=True), s.max(1, keepdims=True)
            out = out + w * (s - lo) / (hi - lo + 1e-9)
        return out


# --------------------------------------------------------------------------
# 4. EVALUATION
# --------------------------------------------------------------------------
def rating_metrics(test, R, svd):
    """RMSE/MAE for three rating predictors: global mean, user+item bias, SVD."""
    g = R.data.mean()
    item_cnt = np.asarray((R > 0).sum(0)).ravel()
    item_mean = np.where(item_cnt > 0, np.asarray(R.sum(0)).ravel() / np.maximum(item_cnt, 1), g)
    nnz = np.diff(R.indptr)
    user_mean = np.asarray(R.sum(1)).ravel() / np.maximum(nnz, 1)
    u, i, y = test.u.values, test.i.values, test.rating.values

    preds = {
        "Global mean": np.full(len(y), g),
        "Item mean": item_mean[i],
        "User+Item bias": np.clip(g + (user_mean[u] - g) + (item_mean[i] - g), 1, 5),
        "SVD": np.clip(np.sum(svd.P[u] * svd.Q[i], 1) + svd.user_mean[u], 1, 5),
    }
    rows = []
    for name, p in preds.items():
        rows.append({"Model": name, "RMSE": np.sqrt(np.mean((p - y) ** 2)),
                     "MAE": np.mean(np.abs(p - y))})
    return pd.DataFrame(rows).set_index("Model").round(4)


def ranking_metrics(model, R, test, eval_users, k=K):
    rel = test[test.rating >= LIKE_THRESHOLD].groupby("u")["i"].apply(set)
    eval_users = [u for u in eval_users if u in rel.index]
    prec, rec, ndcg, hit, recommended = [], [], [], [], set()
    discounts = 1 / np.log2(np.arange(2, k + 2))
    for start in range(0, len(eval_users), 500):
        batch = np.array(eval_users[start:start + 500])
        S = np.array(model.scores(R, batch), dtype=np.float32)
        seen = R[batch].tocoo()
        S[seen.row, seen.col] = -np.inf                       # never recommend seen books
        top = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, top, 1), axis=1)
        top = np.take_along_axis(top, order, 1)
        for row, u in zip(top, batch):
            r = rel[u]
            h = np.array([x in r for x in row], dtype=float)
            prec.append(h.sum() / k)
            rec.append(h.sum() / len(r))
            hit.append(float(h.sum() > 0))
            idcg = discounts[:min(len(r), k)].sum()
            ndcg.append((h * discounts).sum() / idcg)
            recommended.update(row.tolist())
    return {f"Precision@{k}": np.mean(prec), f"Recall@{k}": np.mean(rec),
            f"NDCG@{k}": np.mean(ndcg), f"HitRate@{k}": np.mean(hit),
            "Coverage": len(recommended) / R.shape[1]}


# --------------------------------------------------------------------------
# 5. DEMO HELPERS
# --------------------------------------------------------------------------
def recommend_for_user(model, R, books, user, n=10):
    s = np.array(model.scores(R, np.array([user])))[0]
    s[R[user].indices] = -np.inf
    top = np.argsort(-s)[:n]
    return books.iloc[top][["title", "authors", "average_rating"]]


def similar_books(content_model, books, title_query, n=10):
    match = books[books.title.str.contains(title_query, case=False, regex=False)]
    if match.empty:
        return None
    idx = match.index[0]
    out = books.iloc[content_model.similar_items(idx, n)][["title", "authors", "average_rating"]]
    return books.title[idx], out


# --------------------------------------------------------------------------
# 6. MAIN
# --------------------------------------------------------------------------
def main():
    download_data()
    books, ratings, book_tags, tags = load_data()
    explore(ratings, books)
    train, test, R = prepare(ratings, books)
    ctx = dict(books=books, book_tags=book_tags, tags=tags)

    print("\nFitting models ...")
    pop = Popularity().fit(R)
    content = ContentBased().fit(R, **ctx)
    icf = ItemCF().fit(R)
    svd = SVDMF().fit(R)
    hybrid = Hybrid([svd, icf, content], [0.4, 0.4, 0.2])

    print("\n=== RATING PREDICTION (lower is better) ===")
    rm = rating_metrics(test, R, svd)
    print(rm.to_string())

    print(f"\n=== TOP-{K} RECOMMENDATION QUALITY (higher is better) ===")
    eval_users = rng.choice(R.shape[0], min(N_EVAL_USERS, R.shape[0]), replace=False)
    rows = {}
    for m in [pop, content, icf, svd, hybrid]:
        rows[m.name] = ranking_metrics(m, R, test, eval_users)
        print(f"  evaluated {m.name}")
    rk = pd.DataFrame(rows).T.round(4)
    print("\n" + rk.to_string())

    os.makedirs("outputs", exist_ok=True)
    rm.to_csv("outputs/rating_metrics.csv")
    rk.to_csv("outputs/ranking_metrics.csv")

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ratings.rating.value_counts().sort_index().plot.bar(ax=ax[0], color="#4C72B0")
    ax[0].set(title="Rating distribution", xlabel="Rating", ylabel="Count")
    ratings.groupby("book_id").size().plot.hist(bins=50, ax=ax[1], color="#55A868", log=True)
    ax[1].set(title="Ratings per book (long tail)", xlabel="# ratings")
    rk[[f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}"]].plot.bar(ax=ax[2], rot=30)
    ax[2].set(title=f"Ranking metrics @ {K}")
    plt.tight_layout()
    plt.savefig("outputs/results.png", dpi=130)

    # ---- demo
    print("\n=== DEMO: hybrid recommendations for user 0 ===")
    print(recommend_for_user(hybrid, R, books, 0).to_string(index=False))
    for q in ["Harry Potter and the Sorcerer", "The Hobbit", "Gone Girl"]:
        res = similar_books(content, books, q)
        if res:
            print(f"\n=== Books similar to: {res[0]} ===")
            print(res[1].to_string(index=False))


if __name__ == "__main__":
    main()
