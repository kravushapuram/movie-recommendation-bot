import re
import numpy as np
import pandas as pd
from pathlib import Path
from rapidfuzz import process, fuzz
from sklearn.metrics.pairwise import cosine_similarity

# ---- Paths ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "movies_with_features.parquet"
EMBEDDING_PATH = PROJECT_ROOT / "data" / "processed" / "movie_embeddings.npy"

STOPWORDS = {"the", "a", "an", "and", "of", "to"}

class MovieRecommender:

    def __init__(self):
        print("Loading data...")
        self.df = pd.read_parquet(DATA_PATH)
        self.embeddings = np.load(EMBEDDING_PATH)

        # Normalize embeddings for faster cosine
        self.embeddings = self._normalize(self.embeddings)

        print(f"Loaded {len(self.df)} movies.")

    def _normalize(self, vectors):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / norms

    def normalize_title(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        tokens = [t for t in text.split() if t not in STOPWORDS]
        return " ".join(tokens)


    def _find_best_title_match(self, user_input):

        titles = self.df["title"].tolist()

        normalized_query = self.normalize_title(user_input)

        # Build normalized lookup
        normalized_titles = [self.normalize_title(t) for t in titles]

        # 1️⃣ Exact normalized match
        for original, norm in zip(titles, normalized_titles):
            if norm == normalized_query:
                return original, 100

        # 2️⃣ Substring check (very important)
        for original, norm in zip(titles, normalized_titles):
            if normalized_query in norm:
                return original, 95

        # 3️⃣ Fuzzy match using token_set_ratio (better for unordered tokens)
        match, score, index = process.extractOne(
            normalized_query,
            normalized_titles,
            scorer=fuzz.token_set_ratio
        )

        return titles[index], score


    def get_recommendations(self, title, top_k=10):

        matched_title, score = self._find_best_title_match(title)

        idx = self.df[self.df["title"] == matched_title].index[0]

        query_vector = self.embeddings[idx].reshape(1, -1)

        similarities = cosine_similarity(query_vector, self.embeddings)[0]

        # ---------------------------
        # 1️⃣ GENRE-AWARE FILTERING
        # ---------------------------
        query_genres = set(self.df.iloc[idx]["genres"].split("|"))

        genre_mask = []

        for genres in self.df["genres"]:
            movie_genres = set(genres.split("|"))
            overlap = len(query_genres.intersection(movie_genres))
            genre_mask.append(overlap > 0)

        genre_mask = np.array(genre_mask)

        # Apply mask
        filtered_indices = np.where(genre_mask)[0]

        # ---------------------------
        # 2️⃣ TITLE BOOST
        # ---------------------------
        title_boost = np.zeros(len(self.df))

        for i, movie_title in enumerate(self.df["title"]):
            title_similarity = fuzz.token_set_ratio(
                matched_title.lower(),
                movie_title.lower()
            )

            # Boost only strong matches
            if title_similarity > 85:
                title_boost[i] = 0.10  # 10% boost

        # ---------------------------
        # FINAL SCORE
        # ---------------------------
        final_score = similarities + title_boost

        # Only keep genre-filtered
        final_score_filtered = final_score[filtered_indices]

        sorted_indices = filtered_indices[np.argsort(final_score_filtered)[::-1]]

        # Remove itself
        sorted_indices = [i for i in sorted_indices if i != idx]

        top_indices = sorted_indices[:top_k]

        results = self.df.iloc[top_indices][
            ["title", "year", "genres", "vote_average"]
        ].copy()

        results["final_score"] = final_score[top_indices]

        return results



if __name__ == "__main__":
    recommender = MovieRecommender()

    movie_name = input("Enter movie name: ")
    recommendations = recommender.get_recommendations(movie_name, top_k=10)

    print("\nTop Recommendations:\n")
    print(recommendations)
