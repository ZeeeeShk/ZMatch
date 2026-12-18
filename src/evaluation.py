from preprocessing import movies
from feature_engineering import build_feature_matrix
from ndcg import relevance_scores, ndcg_from_scores
from recommendation import recommend_movies
from diversity import genre_ild, feature_ild


def evaluate_recommendations(movie_title, movies, feature_matrix, top_k=10):
    recommendations = recommend_movies(movie_title, movies, feature_matrix, top_n=top_k)
    if recommendations.empty:
        return {"precision": 0, "recall": 0, "ndcg": 0,"genre_ild": 0, "feature_ild": 0, "recommendations": recommendations}

    scores = relevance_scores(movie_title)
    recommended_ids = recommendations["id"].tolist()

    # Precision and recall: relevant = shares a genre AND a keyword (score 2)
    relevant_count = sum(scores[i] == 2 for i in recommended_ids)
    all_relevant = sum(s == 2 for s in scores.values())

    precision = relevant_count / len(recommendations)
    recall = relevant_count / all_relevant if all_relevant else 0
    # NDCG: uses the 0, 1, 2 scores, so partial matches get partial credit
    ndcg = ndcg_from_scores(recommended_ids, scores)

    genre_diversity = genre_ild(recommended_ids)
    feature_diversity = feature_ild(recommended_ids, movies, feature_matrix)

    return {"precision": precision, "recall": recall, "ndcg": ndcg, "genre_ild": genre_diversity, "feature_ild": feature_diversity, "recommendations": recommendations}
