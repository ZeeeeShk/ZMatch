import streamlit as st
import joblib

from pathlib import Path
from src.recommendation import recommend_movies


# 1. Application configuration
st.set_page_config(
    page_title="ZMatch",
    page_icon="✨",
    layout="wide"
)

# 2. Load model artifacts
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "movie_recommender.joblib"


@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

    movies = model["movies"]
    feature_matrix = model["feature_matrix"]

except FileNotFoundError:

    st.error(
        "Model artifacts not found. "
        "Please run train.py first."
    )

    st.stop()
    

# 3. Application heading
st.title("✨ ZMatch")

st.subheader(
    "Discover movies similar to your favourites."
)

st.write(
    "An intelligent movie recommendation engine! "
    "powered by machine learning and content-based filtering!!"
)

st.divider()

# 4. Movie selection
movie_titles = sorted(
    movies["title"].dropna().unique().tolist()
)

selected_movie = st.selectbox(
    "Select a movie",
    movie_titles,
    index=None,
    placeholder="Search for a movie..."
)

# 5. Recommendation settings
top_n = st.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10
)

# 6. Generate recommendations
if st.button(
    "✨ Find Similar Movies",
    type="primary",
    use_container_width=True
):

    if selected_movie is None:

        st.warning("Please select a movie first.")

    else:

        results = recommend_movies(
            movie_title=selected_movie,
            movies=movies,
            feature_matrix=feature_matrix,
            top_n=top_n
        )

        if results.empty:

            st.warning("No recommendations found.")

        else:

            st.success(
                f"Movies similar to {selected_movie}"
            )

            st.subheader("Your Recommendations")

            for rank, (_, movie) in enumerate(
                results.iterrows(),
                start=1
            ):

                with st.container(border=True):

                    col1, col2 = st.columns([1, 4])

                    with col1:

                        st.markdown(f"### #{rank}")

                        st.metric(
                            "Similarity",
                            f"{movie['similarity_score'] * 100:.2f}%"
                        )

                    with col2:

                        st.markdown(
                            f"### {movie['title']}"
                        )

                        st.write(
                            "**Genres:**",
                            movie["genres"] or "Not available"
                        )

                        st.write(
                            "**Director:**",
                            movie["director"] or "Not available"
                        )

            st.caption(
                "Similarity percentages represent mathematical "
                "similarity, not predicted audience ratings."
            )
            
# 7. Sidebar information
st.sidebar.title("About ✨ZMatch")

st.sidebar.write(
    "✨ZMatch uses content-based filtering "
    "to identify movies with similar metadata."
)

st.sidebar.divider()

st.sidebar.metric(
    "Movies in database",
    len(movies)
)

st.sidebar.write(
    "**Features used:**"
)

st.sidebar.write(
    "- Genre\n"
    "- Overview\n"
    "- Keywords\n"
    "- Director"
)

st.sidebar.caption(
    "Built using Python, Pandas, Scikit-learn "
    "and Streamlit."
)


