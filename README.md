# book-recommendation-system
A Machine Learning Book Recommendation System built on the Goodbooks-10k dataset (10,000 books, ~1.1M sampled ratings). We compared five models: Popularity, Content-Based (TF-IDF), Item-CF, SVD, and a 40/40/20 Hybrid blend. The Hybrid model won all top-10 ranking metrics, achieving an 86.12% Hit-Rate@10 and 0.3197 NDCG@10
# Book Recommendation System

A Machine Learning project that combines collaborative filtering and content-based filtering to recommend unread books a user is likely to enjoy.

## Overview
Readers face thousands of book choices and high data sparsity when rating titles. Using the **Goodbooks-10k** dataset, this project builds and compares five recommendation models—from a simple popularity baseline to a weighted hybrid recommender—and evaluates them on both rating prediction accuracy and top-10 ranking quality.

* **Dataset:** [Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) (10,000 books, 53,424 users, 5.98M ratings; 98.9% matrix sparsity)
* **Experiment Setup:** 10,000 sampled users (~1.1M ratings), per-user 80/20 train-test split, ratings ≥ 4 stars treated as relevant, evaluated on 2,000 users (excluding already-read books).

---

## Models Compared
1. **Popularity (Baseline):** Bayesian-average rating; recommends the same top books to everyone.
2. **Content-Based Filtering:** TF-IDF on book tags (top 30 per book) and authors to recommend similar titles.
3. **Item-Based Collaborative Filtering (Item-CF):** Cosine similarity on mean-centered user ratings (top 50 neighbors per book).
4. **SVD (Matrix Factorization):** Truncated SVD with 50 latent factors to learn hidden user-book patterns.
5. **Hybrid Model:** Min-max normalized weighted blend of **40% SVD + 40% Item-CF + 20% Content-Based**.

---

## Results

### Top-10 Ranking Performance (Higher is Better)
| Model | Precision@10 | Recall@10 | NDCG@10 | Hit-Rate@10 | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Popularity | 0.0144 | 0.0097 | 0.0125 | 12.93% | 0.16% |
| Content-Based | 0.1300 | 0.0890 | 0.1539 | 60.57% | 27.6% |
| Item-CF | 0.2513 | 0.1668 | 0.3030 | 84.02% | **40.4%** |
| SVD | 0.0936 | 0.0625 | 0.1215 | 54.31% | 2.7% |
| **Hybrid** | **0.2688** | **0.1788** | **0.3197** | **86.12%** | 38.6% |

### Rating Prediction Error (Lower is Better)
| Model | RMSE |
| :--- | :---: |
| Global Mean | 0.9904 |
| Item Mean | 0.9572 |
| **User + Item Bias** | **0.8667** |
| SVD (50 factors) | 0.8789 |

### Visualizations
![Project Results](results.png)

---

## Key Takeaways
* **Hybrid wins every ranking metric:** 86.12% of evaluated users received at least one liked book in their top 10, compared to 12.93% for Popularity.
* **Low RMSE ≠ Good Rankings:** SVD achieved a strong RMSE (0.8789) but only covered 2.7% of the catalogue in top-10 lists.
* **Cold-Start Mitigation:** Incorporating content-based features (tags and authors) helps recommend lesser-known books with fewer ratings.

---

## How to Run
```bash
pip install numpy pandas scipy scikit-learn matplotlib
python book_recommender.py
