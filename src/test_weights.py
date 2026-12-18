from preprocessing import movies
from feature_engineering import build_feature_matrix
from evaluation import evaluate_recommendations
from ndcg import calculate_ndcg

experiments = {
    "M1_genre_only":{"genre": 1.0, "overview": 0.0, "keywords": 0.0, "director": 0.0},
    "M2_overview_only": {"genre": 0.0, "overview": 1.0, "keywords": 0.0, "director": 0.0},
    "M3_keywords_only": {"genre": 0.0, "overview": 0.0, "keywords": 1.0, "director": 0.0},
    "M4_director_only": {"genre": 0.0, "overview": 0.0, "keywords": 0.0, "director": 1.0},
    "M5_equal_weights": {"genre": 1.0, "overview": 1.0, "keywords": 1.0, "director": 1.0},
    "M6_original_weights": {"genre": 2, "overview": 3, "keywords": 4, "director": 1}
}


for name, weights in experiments.items():
    feature_matrix = build_feature_matrix(movies, weights=weights)
    result = evaluate_recommendations("Interstellar", movies, feature_matrix,top_k=50)

    print(f"\nExperiment {name}")
    print("Weights:", weights)
    print("Precision:", result["precision"])
    print("Recall:", result["recall"])
    print("NDCG@10:", round(calculate_ndcg("Interstellar", feature_matrix), 3))
