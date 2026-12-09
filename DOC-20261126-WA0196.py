"""
Book Recommendation System (Machine Learning Project + Interactive Web UI)
==========================================================================
Dataset : Goodbooks-10k (10,000 books, ~6M ratings from 53k users)
Models  : Popularity, Content-Based (TF-IDF), Item-CF, Truncated SVD, Hybrid
"""
import os
import sys
import subprocess
import urllib.request
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

try:
    import gradio as gr
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gradio"])
    import gradio as gr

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


# --------------------------------------------------------------------------
# 2. PREPROCESS: sample users, train/test split, sparse matrices
# --------------------------------------------------------------------------
def prepare(ratings, books):
    if N_USERS is not None:
        users = rng.choice(ratings.user_id.unique(), N_USERS, replace=False)
        ratings = ratings[ratings.user_id.isin(users)]
    uid_map = {u: i for i, u in enumerate(np.sort(ratings.user_id.unique()))}
    ratings = ratings.assign(u=ratings.user_id.map(uid_map), i=ratings.book_id - 1)

    ratings = ratings.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    ratings["rank"] = ratings.groupby("u").cumcount()
    ratings["n"] = ratings.groupby("u")["u"].transform("size")
    is_test = ratings["rank"] < (ratings["n"] * TEST_FRAC).round().clip(lower=1)
    train, test = ratings[~is_test], ratings[is_test]

    n_users, n_items = len(uid_map), len(books)
    R = sp.csr_matrix((train.rating.values.astype(np.float32), (train.u, train.i)),
                      shape=(n_users, n_items))
    print(f"Train ratings: {len(train):,} | Test ratings: {len(test):,} "
          f"| Users: {n_users:,} | Items: {n_items:,}")
    return train, test, R


# --------------------------------------------------------------------------
# 3. MODELS
# --------------------------------------------------------------------------
class Popularity:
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
    name = "Content-based"

    def fit(self, R, books, book_tags, tags, **_):
        tag_names = tags.set_index("tag_id").tag_name
        gid2idx = {g: i for i, g in enumerate(books.goodreads_book_id)}
        bt = book_tags[book_tags.goodreads_book_id.isin(gid2idx)].copy()
        bt = bt.sort_values("count", ascending=False).groupby("goodreads_book_id").head(30)
        bt["row"] = bt.goodreads_book_id.map(gid2idx)
        tag_ids = {t: j for j, t in enumerate(bt.tag_id.unique())}
        T = sp.csr_matrix((bt["count"].astype(float), (bt.row, bt.tag_id.map(tag_ids))),
                          shape=(len(books), len(tag_ids)))
        T = TfidfTransformer(sublinear_tf=True).fit_transform(T)

        authors = books.authors.fillna("").str.split(", ")
        a_ids, rows, cols = {}, [], []
        for r, lst in enumerate(authors):
            for a in lst:
                rows.append(r); cols.append(a_ids.setdefault(a, len(a_ids)))
        A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(books), len(a_ids)))
        A = TfidfTransformer().fit_transform(A)

        self.X = normalize(sp.hstack([T, 0.5 * A]).tocsr())
        self.tag_names = tag_names
        return self

    def scores(self, R, users):
        liked = (R[users] >= LIKE_THRESHOLD).astype(np.float32)
        profile = normalize(liked @ self.X)
        return (profile @ self.X.T).toarray()

    def similar_items(self, idx, n=10):
        sims = (self.X[idx] @ self.X.T).toarray().ravel()
        sims[idx] = -1
        return np.argsort(-sims)[:n]


class ItemCF:
    name = "Item-CF"

    def fit(self, R, **_):
        Rc = R.copy().astype(np.float32)
        user_mean = np.asarray(Rc.sum(1)).ravel() / np.maximum(np.diff(Rc.indptr), 1)
        Rc.data -= np.repeat(user_mean, np.diff(Rc.indptr))
        Xn = normalize(Rc.tocsc(), axis=0)
        S = (Xn.T @ Xn).toarray().astype(np.float32)
        np.fill_diagonal(S, 0)
        k = 50
        thresh = -np.partition(-S, k, axis=1)[:, k][:, None]
        S[S < thresh] = 0
        self.S = np.maximum(S, 0)
        return self

    def scores(self, R, users):
        liked = (R[users] >= LIKE_THRESHOLD).astype(np.float32)
        return np.asarray(liked @ self.S)


class SVDMF:
    name = "SVD"

    def fit(self, R, k=SVD_FACTORS, **_):
        R = R.astype(np.float32)
        nnz = np.diff(R.indptr)
        self.user_mean = np.asarray(R.sum(1)).ravel() / np.maximum(nnz, 1)
        Rc = R.copy()
        Rc.data -= np.repeat(self.user_mean, nnz)
        U, s, Vt = svds(Rc, k=k, random_state=SEED)
        self.P = U * np.sqrt(s)
        self.Q = Vt.T * np.sqrt(s)
        return self

    def predict_ratings(self, users):
        return self.user_mean[users][:, None] + self.P[users] @ self.Q.T

    def scores(self, R, users):
        return self.predict_ratings(users)


class Hybrid:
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
# 4. RECOMMENDATION HELPERS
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
# 5. INTERACTIVE FRONTEND (GRADIO)
# --------------------------------------------------------------------------
def launch_frontend(R, books, pop, content, icf, svd, hybrid):
    models_map = {
        "Hybrid (40% SVD + 40% Item-CF + 20% Content)": hybrid,
        "Item-Based Collaborative Filtering (Item-CF)": icf,
        "SVD (Matrix Factorization - 50 Factors)": svd,
        "Content-Based Filtering (TF-IDF)": content,
        "Popularity Baseline": pop,
    }

    def get_user_recs(user_id, model_name):
        uid = int(np.clip(user_id, 0, R.shape[0] - 1))
        model = models_map[model_name]

        # Books the user already rated >= 4 in training set
        row = R[uid]
        mask = row.data >= LIKE_THRESHOLD
        liked_idx = row.indices[mask]
        liked_scores = row.data[mask]
        if len(liked_idx) > 0:
            order = np.argsort(-liked_scores)
            liked_df = books.iloc[liked_idx[order]][["title", "authors"]].copy()
            liked_df["User Rating"] = liked_scores[order].astype(int)
            liked_df = liked_df.head(10).rename(columns={"title": "Book Title", "authors": "Author(s)"})
        else:
            liked_df = pd.DataFrame({"Info": ["No books rated 4+ stars in training data for this user."]})

        # Top-10 unread recommendations
        recs = recommend_for_user(model, R, books, uid, n=10).copy()
        recs.insert(0, "Rank", range(1, len(recs) + 1))
        recs = recs.rename(columns={
            "title": "Recommended Book",
            "authors": "Author(s)",
            "average_rating": "Avg Rating"
        })
        return liked_df, recs

    def get_similar_books(query):
        if not query or not query.strip():
            return "Please enter a book title.", pd.DataFrame()
        res = similar_books(content, books, query.strip(), n=10)
        if res is None:
            return f"No match found for '{query}'. Try another title from Goodbooks-10k.", pd.DataFrame()
        matched_title, sim_df = res
        sim_df = sim_df.copy()
        sim_df.insert(0, "Rank", range(1, len(sim_df) + 1))
        sim_df = sim_df.rename(columns={
            "title": "Similar Book",
            "authors": "Author(s)",
            "average_rating": "Avg Rating"
        })
        return f"Showing top 10 similar books to: **{matched_title}**", sim_df

    with gr.Blocks(title="Book Recommendation System", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Book Recommendation System\n"
            "Interactive demo powered by **Goodbooks-10k** (~1.1M ratings) combining "
            "**SVD**, **Item-Based Collaborative Filtering**, and **Content-Based TF-IDF**."
        )

        with gr.Tab("Personalized User Recommendations"):
            gr.Markdown("Select any user ID (`0` to `9999`) and compare how different models recommend unread books based on their reading history.")
            with gr.Row():
                user_input = gr.Number(value=0, label="User ID (0 - 9999)", precision=0, minimum=0, maximum=R.shape[0] - 1)
                model_dropdown = gr.Dropdown(
                    choices=list(models_map.keys()),
                    value="Hybrid (40% SVD + 40% Item-CF + 20% Content)",
                    label="Recommendation Model"
                )
                rec_btn = gr.Button("Generate Top 10 Recommendations", variant="primary")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### User's Past Liked Books (4–5 Stars)")
                    liked_table = gr.Dataframe(interactive=False)
                with gr.Column(scale=1):
                    gr.Markdown("### Top 10 Unread Book Recommendations")
                    recs_table = gr.Dataframe(interactive=False)

            rec_btn.click(get_user_recs, inputs=[user_input, model_dropdown], outputs=[liked_table, recs_table])
            demo.load(get_user_recs, inputs=[user_input, model_dropdown], outputs=[liked_table, recs_table])

        with gr.Tab("'If You Liked...' Book Search"):
            gr.Markdown("Search any book title in the dataset to find similar books using **TF-IDF Content-Based Filtering** (tags + authors).")
            with gr.Row():
                title_input = gr.Textbox(value="The Hobbit", label="Book Title", placeholder="Type a book title...")
                sim_btn = gr.Button("Find Similar Books", variant="primary")
            match_status = gr.Markdown()
            sim_table = gr.Dataframe(interactive=False)

            gr.Examples(
                examples=[
                    ["The Hobbit"],
                    ["Harry Potter and the Sorcerer's Stone"],
                    ["Gone Girl"],
                    ["The Hunger Games"],
                    ["The Alchemist"],
                ],
                inputs=title_input,
            )
            sim_btn.click(get_similar_books, inputs=title_input, outputs=[match_status, sim_table])
            demo.load(get_similar_books, inputs=title_input, outputs=[match_status, sim_table])

    demo.launch(share=True, debug=False)


# --------------------------------------------------------------------------
# 6. MAIN
# --------------------------------------------------------------------------
def main():
    download_data()
    books, ratings, book_tags, tags = load_data()
    explore(ratings, books)
    train, test, R = prepare(ratings, books)
    ctx = dict(books=books, book_tags=book_tags, tags=tags)

    print("\nTraining models ...")
    pop = Popularity().fit(R)
    content = ContentBased().fit(R, **ctx)
    icf = ItemCF().fit(R)
    svd = SVDMF().fit(R)
    hybrid = Hybrid([svd, icf, content], [0.4, 0.4, 0.2])

    print("\nLaunching interactive web frontend ...")
    launch_frontend(R, books, pop, content, icf, svd, hybrid)


if __name__ == "__main__":
    main()
