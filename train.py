from pathlib import Path
import joblib

from src.preprocessing import movies
from src.feature_engineering import build_feature_matrix

# Project directories
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)

# Define model weights
weights = {
    "genre": 2.0,
    "overview": 3.0,
    "keywords": 4.0,
    "director": 1.0
}

# Build feature matrix
print("Building movie feature matrix...")

feature_matrix = build_feature_matrix(movies.copy(),weights=weights)

# Save model artifacts
model_artifacts = {
    "movies": movies.reset_index(drop=True),
    "feature_matrix": feature_matrix,
    "weights": weights
}

joblib.dump(
    model_artifacts,
    ARTIFACT_DIR / "movie_recommender.joblib",
    compress=3
)

print("Model training completed!")
print("Total movies:", len(movies))
print("Feature matrix:", feature_matrix.shape)
print("Artifacts saved successfully!")
