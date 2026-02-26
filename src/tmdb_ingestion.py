import requests
import os
import time
import json
from config import API_TOKEN

# ======================
# CONFIG
# ======================

BASE_URL = "https://api.themoviedb.org/3"
LANGUAGE = "en-US"
TARGET_PAGES = 500  # 500 pages * 20 = 10,000 movies
SLEEP_SECONDS = 0.25

HEADERS = {
    "accept": "application/json",
    "Authorization": f"Bearer {API_TOKEN}"
}

# ======================
# HELPERS
# ======================

def safe_request(url, params=None, retries=3):
    for attempt in range(retries):
        response = requests.get(url, headers=HEADERS, params=params)
        
        if response.status_code == 200:
            return response.json()
        
        if response.status_code == 429:
            print("Rate limited. Sleeping...")
            time.sleep(2)
            continue
        
        print(f"Error {response.status_code}: {response.text}")
        time.sleep(1)

    return None


def save_json(data, folder, filename):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ======================
# STEP 1: COLLECT MOVIE IDS
# ======================

movie_ids = set()

print("Fetching movie IDs...")

for page in range(1, TARGET_PAGES + 1):
    params = {
        "language": LANGUAGE,
        "sort_by": "popularity.desc",
        "page": page
    }

    data = safe_request(f"{BASE_URL}/discover/movie", params)

    if not data:
        continue

    for movie in data["results"]:
        movie_ids.add(movie["id"])

    print(f"Collected page {page}, total IDs: {len(movie_ids)}")
    time.sleep(SLEEP_SECONDS)

print(f"Total unique movie IDs collected: {len(movie_ids)}")


# ======================
# STEP 2: FETCH DETAILS
# ======================

print("Fetching movie details...")

for idx, movie_id in enumerate(movie_ids):

    # Movie details
    movie_data = safe_request(
        f"{BASE_URL}/movie/{movie_id}",
        {"language": LANGUAGE}
    )

    if movie_data:
        save_json(movie_data, "data/raw/movies", f"{movie_id}.json")

    # Credits
    credits_data = safe_request(
        f"{BASE_URL}/movie/{movie_id}/credits"
    )

    if credits_data:
        save_json(credits_data, "data/raw/credits", f"{movie_id}.json")

    # Keywords
    keywords_data = safe_request(
        f"{BASE_URL}/movie/{movie_id}/keywords"
    )

    if keywords_data:
        save_json(keywords_data, "data/raw/keywords", f"{movie_id}.json")

    if idx % 100 == 0:
        print(f"Processed {idx} movies")

    time.sleep(SLEEP_SECONDS)

print("Ingestion complete.")
