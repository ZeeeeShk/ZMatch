import json
import numpy as np
import pandas as pd
import ast

from preprocessing import extract_names, movies, genre_sets, keyword_sets
from feature_engineering import build_feature_matrix
from evaluation import evaluate_recommendations
from recommendation import recommend_movies

feature_matrix = build_feature_matrix(movies)

movie_title = "Interstellar"
top_k = 10

result = evaluate_recommendations(movie_title, movies, feature_matrix, top_k=10)

movies = movies.dropna(subset=['genres', 'keywords', 'title'])

def relevance_scores(movie_title, movies):
    """+1 for a shared genre, +1 for a shared keyword, for every other movie."""
    matches = movies[movies["title"].str.casefold() == movie_title.casefold()]
    if matches.empty:
        raise ValueError(f"Movie '{movie_title}' not found!")
    ref_id = matches.iloc[0]["id"]
    ids = movies["id"][movies["id"] != ref_id]

    scores = [
        int(bool(genre_sets[i] & genre_sets[ref_id]))
        + int(bool(keyword_sets[i] & keyword_sets[ref_id]))
        for i in ids
    ]
    return pd.Series(scores, index=ids)


def dcg(relevance):
    return sum(r / np.log2(i + 2) for i, r in enumerate(relevance))


movie_title = "Interstellar"
feature_matrix = build_feature_matrix(movies)
recommendations = recommend_movies(movie_title, movies, feature_matrix, top_k)
scores = relevance_scores(movie_title, movies)

# Scores in the order the recommender returned the movies
relevance = scores.loc[recommendations["id"]].tolist()
ideal = scores.nlargest(top_k).tolist()

# For precision and recall, "relevant" means shares a genre AND a keyword
hits = sum(r == 2 for r in relevance)
total_relevant = int((scores == 2).sum())

print("Relevance of recommendations:", relevance)
print(f"Precision@{top_k}: {hits / top_k:.3f}")
print(f"Recall@{top_k}: {hits / total_relevant if total_relevant else 0:.3f}  ({hits} of {total_relevant})")
print(f"NDCG@{top_k}: {dcg(relevance) / dcg(ideal) if dcg(ideal) else 0:.3f}")
print(f"GenreILD@{top_k}: {result['genre_ild']:.3f}")
print(f"FeatureILD@{top_k}: {result['feature_ild']:.3f}")
print(recommendations[["title", "similarity_score"]].to_string(index=False))
