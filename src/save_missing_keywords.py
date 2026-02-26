import requests
import json
import os
from config import API_TOKEN

# ======================
# CONFIG
# ======================

BASE_URL = "https://api.themoviedb.org/3"
MOVIE_ID = 36643

HEADERS = {
    "accept": "application/json",
    "Authorization": f"Bearer {API_TOKEN}"
}

# Fetch and save keywords for movie ID 36643
url = f"{BASE_URL}/movie/{MOVIE_ID}/keywords"
response = requests.get(url, headers=HEADERS)

if response.status_code == 200:
    data = response.json()
    
    # Save the file
    folder = "data/raw/keywords"
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{MOVIE_ID}.json")
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Successfully saved keywords for movie {MOVIE_ID}")
else:
    print(f"✗ Failed to fetch keywords for movie {MOVIE_ID}")
    print(f"Status: {response.status_code}")
