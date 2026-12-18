"""The one definition of relevance, shared by all evaluation scripts."""
import numpy as np

from preprocessing import movies, genre_sets, keyword_sets
from recommendation import recommend_movies


def relevance_scores(movie_title):
    """+1 for a shared genre, +1 for a shared keyword, for every other movie."""
    matches = movies[movies["title"].str.strip().str.casefold()
                     == movie_title.strip().casefold()]
    if matches.empty:
        raise ValueError(f"Movie '{movie_title}' not found!")
    ref_id = matches.iloc[0]["id"]

    return {
        i: int(bool(genre_sets[i] & genre_sets[ref_id]))
           + int(bool(keyword_sets[i] & keyword_sets[ref_id]))
        for i in movies["id"] if i != ref_id
    }


def dcg(relevance):
    return sum(r / np.log2(i + 2) for i, r in enumerate(relevance))


def ndcg_from_scores(recommended_ids, scores):
    idcg = dcg(sorted(scores.values(), reverse=True)[:len(recommended_ids)])
    return dcg([scores[i] for i in recommended_ids]) / idcg if idcg else 0.0


def calculate_ndcg(movie_title, feature_matrix, k=10):
    recommended = recommend_movies(movie_title, movies, feature_matrix, top_n=k)
    return ndcg_from_scores(recommended["id"].tolist(), relevance_scores(movie_title))
