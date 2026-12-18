from itertools import combinations

from preprocessing import genre_sets


def _mean_pairwise(items, distance):
    if len(items) < 2:
        return 0.0
    pairs = list(combinations(items, 2))
    return sum(distance(a, b) for a, b in pairs) / len(pairs)


def _jaccard_distance(a, b):
    union = a | b
    return 1.0 - len(a & b) / len(union) if union else 0.0


def genre_ild(recommended_ids, k=None):
    ids = list(recommended_ids)[:k] if k else list(recommended_ids)
    return _mean_pairwise([genre_sets[i] for i in ids], _jaccard_distance)


def feature_ild(recommended_ids, movies, feature_matrix, k=None):
    ids = list(recommended_ids)[:k] if k else list(recommended_ids)
    if len(ids) < 2:
        return 0.0
    row_of = {movie_id: row for row, movie_id in enumerate(movies["id"])}
    rows = feature_matrix[[row_of[i] for i in ids]]
    sim = (rows @ rows.T).toarray()
    n = len(ids)
    off_diagonal_sum = sim.sum() - sim.trace()
    mean_sim = off_diagonal_sum / (n * (n - 1))
    return 1.0 - mean_sim
