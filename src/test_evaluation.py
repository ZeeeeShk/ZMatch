from preprocessing import movies
from feature_engineering import build_feature_matrix
from evaluation import evaluate_recommendations

feature_matrix = build_feature_matrix(movies)

result = evaluate_recommendations("Interstellar", movies, feature_matrix, top_k=10)

print("Precision:", result["precision"])
print("Recall:", result["recall"])

print("\nRecommendations:")
print(result["recommendations"])