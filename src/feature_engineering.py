import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import hstack, csr_matrix

def build_feature_matrix(movies, weights=None):

    # Handle missing values
    columns = ["genres", "overview", "keywords", "director"]

    for column in columns:
        movies[column] = movies[column].fillna("").astype(str)

    genre_vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )
    overview_vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2)
    )
    keyword_vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )
    director_vectorizer = TfidfVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b\w[\w'-]*\b"
    )
    
    # feature matrices
    
    genre_matrix = genre_vectorizer.fit_transform(
        movies["genres"]
    )
    overview_matrix = overview_vectorizer.fit_transform(
        movies["overview"]
    )
    keyword_matrix = keyword_vectorizer.fit_transform(
        movies["keywords"]
    )
    director_matrix = director_vectorizer.fit_transform(
        movies["director"]
    )
    
    # Normalize matrices
    genre_matrix = normalize(genre_matrix)
    overview_matrix = normalize(overview_matrix)
    keyword_matrix = normalize(keyword_matrix)
    director_matrix = normalize(director_matrix)
    
    if weights is None:
        weights = {"genre": 2.0, "overview": 3.0, "keywords": 4.0, "director": 1.0}
        
    genre_matrix = genre_matrix * np.sqrt(weights["genre"])
    overview_matrix = overview_matrix * np.sqrt(weights["overview"])
    keyword_matrix = keyword_matrix * np.sqrt(weights["keywords"])
    director_matrix = director_matrix * np.sqrt(weights["director"])

    final_matrix = hstack([
        genre_matrix,
        overview_matrix,
        keyword_matrix,
        director_matrix
    ], format="csr")
    
    final_matrix = normalize(final_matrix)

    return final_matrix
