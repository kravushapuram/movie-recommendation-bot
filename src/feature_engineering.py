import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import re
import pickle

# ---- Paths ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "movies.parquet"
EMBEDDING_PATH = PROJECT_ROOT / "data" / "processed" / "movie_embeddings.npy"
FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "movies_with_features.parquet"

# ---- Load Model Once ----
model = SentenceTransformer("all-MiniLM-L6-v2")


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
        df["genres"] + " " +
        df["cast"] + " " +
        df["director"] + " " +
        df["keywords"]
    )

    df["combined_features"] = df["combined_features"].apply(clean_text)

    return df


def generate_embeddings(texts):
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=64
    )
    return embeddings


def main():
    print("Loading dataset...")
    df = pd.read_parquet(DATA_PATH)

    print("Building combined features...")
    df = build_combined_features(df)

    print("Generating embeddings...")
    embeddings = generate_embeddings(df["combined_features"].tolist())

    print("Saving outputs...")
    df.to_parquet(FEATURE_DATA_PATH, index=False)
    np.save(EMBEDDING_PATH, embeddings)

    print("Done.")
    print(f"Embeddings shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
