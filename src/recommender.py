import re
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from rapidfuzz import process, fuzz
from openai import OpenAI
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from datetime import datetime
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import OPENAI_API_TOKEN, PINECONE_API_KEY, PINECONE_INDEX, EMBEDDING_MODEL

# ---- Paths ----
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "movies_with_features.parquet"
USER_HISTORY_PATH = PROJECT_ROOT / "data" / "user_history.json"

# ---- Initialize Clients ----
openai_client = OpenAI(api_key=OPENAI_API_TOKEN)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX)

STOPWORDS = {"the", "a", "an", "and", "of", "to"}


class MovieRecommender:

    def __init__(self):
        print("Loading data...")
        self.df = pd.read_parquet(DATA_PATH)
        
        # Initialize BM25 for keyword search
        self._init_bm25()
        
        # Load or initialize user history
        self.user_history = self._load_user_history()
        
        print(f"Loaded {len(self.df)} movies.")

    def _init_bm25(self):
        """Initialize BM25 index for keyword-based search"""
        # Split text into tokens for BM25
        corpus = []
        for _, row in self.df.iterrows():
            text = f"{row.get('title', '')} {row.get('genres', '')} {row.get('overview', '')}"
            tokens = text.lower().split()
            corpus.append(tokens)
        
        self.bm25 = BM25Okapi(corpus)

    def _load_user_history(self):
        """Load user interaction history for personalization"""
        if USER_HISTORY_PATH.exists():
            with open(USER_HISTORY_PATH, 'r') as f:
                return json.load(f)
        return {}

    def _save_user_history(self):
        """Save user history to file"""
        USER_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(USER_HISTORY_PATH, 'w') as f:
            json.dump(self.user_history, f, indent=2)

    def normalize_title(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        tokens = [t for t in text.split() if t not in STOPWORDS]
        return " ".join(tokens)

    def _find_best_title_match(self, user_input):
        """Find closest movie title match"""
        titles = self.df["title"].tolist()
        normalized_query = self.normalize_title(user_input)
        normalized_titles = [self.normalize_title(t) for t in titles]

        # 1️⃣ Exact match
        for original, norm in zip(titles, normalized_titles):
            if norm == normalized_query:
                return original, 100

        # 2️⃣ Substring match
        for original, norm in zip(titles, normalized_titles):
            if normalized_query in norm:
                return original, 95

        # 3️⃣ Fuzzy match
        match, score, index = process.extractOne(
            normalized_query,
            normalized_titles,
            scorer=fuzz.token_set_ratio
        )
        return titles[index], score

    def _semantic_search(self, query_text, top_k=50):
        """Query Pinecone for semantic similarity"""
        # Generate embedding for query
        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=query_text
        )
        query_vector = response.data[0].embedding

        # Query Pinecone
        results = index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True
        )

        return results

    def _bm25_search(self, query_text, top_k=50):
        """BM25 keyword-based search"""
        tokens = query_text.lower().split()
        scores = self.bm25.get_scores(tokens)
        
        # Get top_k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        return {
            "indices": top_indices.tolist(),
            "scores": scores[top_indices].tolist()
        }

    def _ensemble_scoring(self, matched_title, semantic_results, bm25_results):
        """
        Combine multiple scoring factors (weights sum to 100%):
        - Semantic similarity (55%): OpenAI embeddings + Pinecone vector search
        - Keyword relevance (15%): BM25 ranking of movie metadata
        - Genre match (12%): Overlap with query movie genres
        - Popularity/Rating (8%): Vote average normalization
        - Title keyword boost (7%): Franchise/keyword matching across titles
        - User preference history (3%): Personalization bonus
        """
        
        query_idx = self.df[self.df["title"] == matched_title].index[0]
        query_genres = set(self.df.iloc[query_idx]["genres"].split("|"))
        query_rating = self.df.iloc[query_idx]["vote_average"]
        
        # Build scoring dict
        scores = {}
        
        # 1️⃣ Semantic scores (55%)
        for match in semantic_results["matches"]:
            movie_id = int(match["id"])
            scores[movie_id] = {"semantic": match["score"] * 0.55}
        
        # 2️⃣ BM25 scores (15%)
        for idx, bm25_score in zip(bm25_results["indices"], bm25_results["scores"]):
            movie_id = int(self.df.iloc[idx]["id"])
            if movie_id not in scores:
                scores[movie_id] = {}
            # Normalize BM25 (0-1 range)
            norm_bm25 = min(bm25_score / 50.0, 1.0)
            scores[movie_id]["bm25"] = norm_bm25 * 0.15
        
        # 3️⃣ Genre match (12%)
        for movie_id in scores:
            movie_idx = self.df[self.df["id"] == movie_id].index
            if len(movie_idx) > 0:
                movie_idx = movie_idx[0]
                movie_genres = set(self.df.iloc[movie_idx]["genres"].split("|"))
                overlap = len(query_genres.intersection(movie_genres)) / len(query_genres)
                scores[movie_id]["genre"] = overlap * 0.12
        
        # 4️⃣ Popularity/Rating (8%)
        max_rating = self.df["vote_average"].max()
        for movie_id in scores:
            movie_idx = self.df[self.df["id"] == movie_id].index
            if len(movie_idx) > 0:
                movie_idx = movie_idx[0]
                movie_rating = self.df.iloc[movie_idx]["vote_average"]
                norm_rating = (movie_rating / max_rating) if max_rating > 0 else 0
                scores[movie_id]["rating"] = norm_rating * 0.08
        
        # 5️⃣ User history boost (3%)
        for movie_id in scores:
            if str(movie_id) in self.user_history:
                scores[movie_id]["history"] = 0.03
            else:
                scores[movie_id]["history"] = 0
        
        # 6️⃣ Title keyword boost - boost movies with similar title keywords (7%)
        query_title_tokens = set(matched_title.lower().split())
        for movie_id in scores:
            movie_idx = self.df[self.df["id"] == movie_id].index
            if len(movie_idx) > 0:
                movie_idx = movie_idx[0]
                movie_title = self.df.iloc[movie_idx]["title"].lower()
                movie_tokens = set(movie_title.split())
                
                # Calculate keyword overlap
                keyword_overlap = len(query_title_tokens.intersection(movie_tokens)) / max(len(query_title_tokens), 1)
                if keyword_overlap > 0.3:  # If at least 30% of keywords match
                    scores[movie_id]["title_boost"] = keyword_overlap * 0.07
                else:
                    scores[movie_id]["title_boost"] = 0
        
        # Calculate total scores
        final_scores = {}
        for movie_id, components in scores.items():
            final_scores[movie_id] = sum(components.values())
        
        return final_scores

    def get_recommendations(self, title, top_k=10, user_id="default"):
        """Get recommendations using hybrid search + ensemble scoring"""
        
        matched_title, match_score = self._find_best_title_match(title)
        print(f"Matched: {matched_title} (score: {match_score})")
        
        # Semantic search
        semantic_results = self._semantic_search(matched_title, top_k=50)
        
        # BM25 search
        bm25_results = self._bm25_search(matched_title, top_k=50)
        
        # Ensemble scoring
        final_scores = self._ensemble_scoring(matched_title, semantic_results, bm25_results)
        
        # Sort by final score
        sorted_movies = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Get top_k (excluding the query movie itself)
        query_movie_id = int(self.df[self.df["title"] == matched_title]["id"].values[0])
        top_movies = [m for m in sorted_movies if m[0] != query_movie_id][:top_k]
        
        # Prepare results
        results_list = []
        for movie_id, score in top_movies:
            movie_data = self.df[self.df["id"] == movie_id]
            if len(movie_data) > 0:
                results_list.append({
                    "title": movie_data["title"].values[0],
                    "year": movie_data["year"].values[0],
                    "genres": movie_data["genres"].values[0],
                    "vote_average": movie_data["vote_average"].values[0],
                    "ensemble_score": score
                })
        
        results = pd.DataFrame(results_list)
        
        # Track user interaction
        self._track_interaction(user_id, matched_title)
        
        return results

    def _track_interaction(self, user_id, movie_title):
        """Track user interactions for personalization"""
        if user_id not in self.user_history:
            self.user_history[user_id] = []
        
        self.user_history[user_id].append({
            "movie": movie_title,
            "timestamp": datetime.now().isoformat()
        })
        
        self._save_user_history()


if __name__ == "__main__":
    recommender = MovieRecommender()

    movie_name = input("Enter movie name: ")
    recommendations = recommender.get_recommendations(movie_name, top_k=10)

    print("\nTop Recommendations:\n")
    print(recommendations)
