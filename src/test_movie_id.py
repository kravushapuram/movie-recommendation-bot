import requests
import json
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

# Test fetching keywords for movie ID 36643
print(f"Testing keywords fetch for movie ID: {MOVIE_ID}")
print("-" * 50)

url = f"{BASE_URL}/movie/{MOVIE_ID}/keywords"
response = requests.get(url, headers=HEADERS)

print(f"Status Code: {response.status_code}")
print(f"Response: {response.text}")

if response.status_code == 200:
    data = response.json()
    print(f"\nSuccess! Keywords data:")
    print(json.dumps(data, indent=2))
else:
    print(f"\nError fetching keywords for movie {MOVIE_ID}")
