from preprocessing import movies
from feature_engineering import build_feature_matrix

feature_matrix = build_feature_matrix(movies)

print("Feature matrix shape:", feature_matrix.shape)
print("Number of movies:", feature_matrix.shape[0])
print("Number of features:", feature_matrix.shape[1])
print("Matrix type:", type(feature_matrix))

print("Sparse matrix:", feature_matrix.shape)
print("Non-zero values:", feature_matrix.nnz)
print("Memory usage:", feature_matrix.data.nbytes / (1024 ** 2), "MB")

print("Test:", movies.head())
print("Columns: ", movies.columns.tolist())