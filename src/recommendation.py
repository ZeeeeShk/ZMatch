import numpy as np
import pandas as pd

def recommend_movies(movie_title, movies, feature_matrix, top_n=10):
    movies = movies.reset_index(drop=True)
    
    matches = movies[
        movies["title"].str.strip().str.casefold() == movie_title.strip().casefold()]
    if matches.empty:
        print(f"Movie '{movie_title}' not found.")
        #return empty DataFrame
        return pd.DataFrame()
    if len(matches) > 1:
        print(f"Found {len(matches)} movies with this title. Using the first match.")
    
    movie_index = matches.index[0]
    movie_vector = feature_matrix[movie_index]
    similarity_scores = (feature_matrix @ movie_vector.T).toarray().flatten()
    # remove the selected movie from the recommendations
    similarity_scores[movie_index] = -1
    
    #argsort gives indexes of sorted array in dscending order; therefore, top_indices will be the first top_n indexes
    top_indices = np.argsort(similarity_scores)[::-1][:top_n]
    
    # makes a dataframe consisting of the top_n recommended movies 
    recommendations = movies.iloc[top_indices][["id", "title", "genres", "director"]].copy()
    
    #adding a column to the recommendations dataframe to show the similarity score of each recommended movie
    recommendations["similarity_score"] = (similarity_scores[top_indices])
    
    return recommendations.reset_index(drop=True)
