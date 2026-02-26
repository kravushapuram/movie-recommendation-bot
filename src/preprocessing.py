import os
import json
import pandas as pd
from pathlib import Path

# Get project root dynamically
PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_PATH = PROJECT_ROOT / "data" / "raw"

MOVIES_PATH = BASE_PATH / "movies"
CREDITS_PATH = BASE_PATH / "credits"
KEYWORDS_PATH = BASE_PATH / "keywords"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "movies.parquet"



def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_movie_data(movie_json):
    return {
        "id": movie_json.get("id"),
        "title": movie_json.get("title"),
        "overview": movie_json.get("overview"),
        "runtime": movie_json.get("runtime"),
        "vote_average": movie_json.get("vote_average"),
        "vote_count": movie_json.get("vote_count"),
        "popularity": movie_json.get("popularity"),
        "release_date": movie_json.get("release_date"),
        "year": int(movie_json["release_date"][:4]) if movie_json.get("release_date") else None,
        "genres": "|".join([g["name"] for g in movie_json.get("genres", [])]),
    }


def extract_credits_data(credits_json):
    cast = "|".join(
        [member["name"] for member in credits_json.get("cast", [])[:5]]
    )

    director = None
    for crew in credits_json.get("crew", []):
        if crew.get("job") == "Director":
            director = crew.get("name")
            break

    return {
        "id": credits_json.get("id"),
        "cast": cast,
        "director": director,
    }


def extract_keywords_data(keywords_json):
    keywords = "|".join(
        [kw["name"] for kw in keywords_json.get("keywords", [])]
    )

    return {
        "id": keywords_json.get("id"),
        "keywords": keywords,
    }


def build_dataset():
    movie_records = []
    credits_records = []
    keyword_records = []

    # ---- Movies ----
    for file in MOVIES_PATH.glob("*.json"):
        try:
            data = load_json(file)
            movie_records.append(extract_movie_data(data))
        except Exception as e:
            print(f"Movie file error {file}: {e}")
    
    # ---- Credits ----
    for file in CREDITS_PATH.glob("*.json"):
        try:
            data = load_json(file)
            credits_records.append(extract_credits_data(data))
        except Exception as e:
            print(f"Credits file error {file}: {e}")

    # ---- Keywords ----
    for file in KEYWORDS_PATH.glob("*.json"):
        try:
            data = load_json(file)
            keyword_records.append(extract_keywords_data(data))
        except Exception as e:
            print(f"Keyword file error {file}: {e}")

    # Convert to DataFrames
    movies_df = pd.DataFrame(movie_records)
    credits_df = pd.DataFrame(credits_records)
    keywords_df = pd.DataFrame(keyword_records)


    # ---- Join all ----
    df = movies_df.merge(credits_df, on="id", how="left")
    df = df.merge(keywords_df, on="id", how="left")

    # ---- Cleaning ----
    df = df.drop_duplicates(subset=["id"])
    df = df.dropna(subset=["overview"])  # Required for plot-based similarity

    # Save as parquet
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"Saved processed dataset → {OUTPUT_PATH}")
    print(f"Final shape: {df.shape}")


if __name__ == "__main__":
    build_dataset()
