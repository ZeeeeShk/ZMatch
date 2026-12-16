import numpy as np

from recommendation import recommend_movies

def genre_similarity(movie_a, movie_b):
    genres_a = set(movie_a.split())
    genres_b = set(movie_b.split())

    if not genres_a or not genres_b:
        return 0

    return len(genres_a & genres_b) / len(genres_a | genres_b)

def evaluate_recommendations(movie_title, movies, feature_matrix, top_k=10, relevance_threshold=0.3):
    recommendations = recommend_movies(movie_title, movies, feature_matrix, top_n=top_k)
    if recommendations.empty:
        return {"precision": 0, "recall": 0, "recommendations": recommendations}
    input_movie = movies[movies["title"].str.casefold()== movie_title.casefold()].iloc[0]
    relevant_count = 0
    for _, movie in recommendations.iterrows():
        score = genre_similarity(input_movie["genres"], movie["genres"])
        if score >= relevance_threshold:
            relevant_count += 1
    
    precision = relevant_count / len(recommendations)
    
    all_relevant = 0
    for _, movie in movies.iterrows():
        if movie["title"] == movie_title:
            continue

        score = genre_similarity(input_movie["genres"], movie["genres"])
        if score >= relevance_threshold:
            all_relevant += 1

    if all_relevant > 0:
        recall = relevant_count / all_relevant
    else:
        recall = 0


    return {"precision": precision, "recall": recall, "recommendations": recommendations}


