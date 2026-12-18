import pandas as pd
import numpy as np
import json
df1 = pd.read_csv("C:\\Users\\DELL\\z_project\\movie_recommendation\\dataset\\tmdb_5000_credits.csv")
df2=pd.read_csv("C:\\Users\\DELL\\z_project\\movie_recommendation\\dataset\\tmdb_5000_movies.csv")

movies = df2.merge(
    df1,
    left_on="id",
    right_on="movie_id",
    suffixes=("", "_credits")
)

def extract_names(value):

    try:
        data = json.loads(value)
        return " ".join(
            item["name"] for item in data
        )
    except (TypeError, ValueError, KeyError):
        return ""

def extract_director(value):

    try:
        crew = json.loads(value)

        for person in crew:
            if person.get("job") == "Director":
                return person["name"]

        return ""

    except (TypeError, ValueError):
        return ""

movies["genres"] = movies["genres"].apply(extract_names)

movies["keywords"] = movies["keywords"].apply(extract_names)

movies["director"] = movies["crew"].apply(extract_director)

movies["overview"] = movies["overview"].fillna("")

#print(movies.head())

#print(movies.shape)

#print(movies.isnull().sum())

#print(movies.head(10))
#print(movies.columns)

movies = movies[
    ["id", "title", "genres", "keywords", "overview", "director"]
]

#print(movies.head)

#print(movies.columns)

def extract_name_set(value):
    try:
        return {item["name"] for item in json.loads(value)}
    except (TypeError, ValueError, KeyError):
        return set()

genre_sets = df2.set_index("id")["genres"].apply(extract_name_set)
keyword_sets = df2.set_index("id")["keywords"].apply(extract_name_set)
