from preprocessing import movies
from feature_engineering import build_feature_matrix
from evaluation import evaluate_recommendations

experiments = {"A": {"genre": 2, "overview": 3, "keywords": 3, "director": 2},"B": {"genre": 3, "overview": 3, "keywords": 2, "director": 1},             "C": {"genre": 2, "overview": 4, "keywords": 3, "director": 1},             "D": {"genre": 3, "overview": 2, "keywords": 2, "director": 3},             "E": {"genre": 2, "overview": 3, "keywords": 4, "director": 1}}

for name, weights in experiments.items():
    feature_matrix = build_feature_matrix(movies, weights=weights)
    result = evaluate_recommendations("Interstellar", movies, feature_matrix,top_k=10)

    print(f"\nExperiment {name}")
    print("Weights:", weights)
    print("Precision:", result["precision"])
    print("Recall:", result["recall"])
