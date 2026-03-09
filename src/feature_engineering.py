import pandas as pd
import numpy as np
from pathlib import Path
import sys
from openai import OpenAI
from pinecone import Pinecone
import re

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import OPENAI_API_TOKEN, PINECONE_API_KEY, PINECONE_INDEX, EMBEDDING_MODEL, EMBEDDING_DIMENSION

# ---- Paths ----
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "movies.parquet"
FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "movies_with_features.parquet"

# ---- Initialize Clients ----
openai_client = OpenAI(api_key=OPENAI_API_TOKEN)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX)


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return text


def build_combined_features(df):
    df["overview"] = df["overview"].fillna("")
    df["genres"] = df["genres"].fillna("")
    df["cast"] = df["cast"].fillna("")
    df["director"] = df["director"].fillna("")
    df["keywords"] = df["keywords"].fillna("")

    df["combined_features"] = (
        df["overview"] + " " +
        # df["genres"] + " " +
        # df["cast"] + " " +
        # df["director"] + " " +
        df["keywords"]
    )

    df["combined_features"] = df["combined_features"].apply(clean_text)

    return df


def generate_embeddings_openai(texts, batch_size=20):
    """Generate embeddings using OpenAI's text-embedding-3-large model"""
    embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        print(f"Embedding batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}...")
        
        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )
        
        for item in response.data:
            embeddings.append(item.embedding)
    
    return embeddings


def upsert_to_pinecone(df, embeddings):
    """Upsert embeddings and metadata to Pinecone"""
    vectors_to_upsert = []
    
    for idx, (_, row) in enumerate(df.iterrows()):
        vector_id = str(row.get("id", idx))
        
        # Prepare metadata
        metadata = {
            "title": str(row.get("title", "")),
            "year": int(row.get("year", 0)) if pd.notna(row.get("year")) else 0,
            "genres": str(row.get("genres", "")),
            "overview": str(row.get("overview", ""))[:500],  # limit to 500 chars
            "vote_average": float(row.get("vote_average", 0)) if pd.notna(row.get("vote_average")) else 0,
            "cast": str(row.get("cast", ""))[:200],  # limit to 200 chars
            "director": str(row.get("director", "")),
        }
        
        vectors_to_upsert.append({
            "id": vector_id,
            "values": embeddings[idx],
            "metadata": metadata
        })
    
    # Upsert in batches to Pinecone
    batch_size = 100
    for i in range(0, len(vectors_to_upsert), batch_size):
        batch = vectors_to_upsert[i:i+batch_size]
        index.upsert(vectors=batch)
        print(f"Upserted batch {i//batch_size + 1}/{(len(vectors_to_upsert)-1)//batch_size + 1}...")
    
    print(f"Total vectors upserted: {len(vectors_to_upsert)}")


def main():
    print("Loading dataset...")
    df = pd.read_parquet(DATA_PATH)

    print("Building combined features...")
    df = build_combined_features(df)

    print("Generating embeddings with OpenAI...")
    embeddings = generate_embeddings_openai(df["combined_features"].tolist())

    print("Upserting to Pinecone...")
    upsert_to_pinecone(df, embeddings)

    print("Saving feature dataset...")
    df.to_parquet(FEATURE_DATA_PATH, index=False)

    print("Done!")
    print(f"Total embeddings generated: {len(embeddings)}")
    print(f"Embedding dimension: {len(embeddings[0])}")


if __name__ == "__main__":
    main()
