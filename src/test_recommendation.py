from preprocessing import movies
from feature_engineering import build_feature_matrix
from recommendation import recommend_movies

feature_matrix = build_feature_matrix(movies)

results = recommend_movies(movie_title = "Interstellar", movies = movies, feature_matrix = feature_matrix, top_n = 10)

print(f"movies similar to 'Interstellar':")
print("\nRecommended Movies:")
print(results.to_string(index=False))