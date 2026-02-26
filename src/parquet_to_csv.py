import pandas as pd
from pathlib import Path

# ---- Paths ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "movies_with_features.parquet"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "movies_with_features.csv"


def convert_parquet_to_csv():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Parquet file not found at {INPUT_PATH}")

    print("Loading parquet file...")
    df = pd.read_parquet(INPUT_PATH)

    print(f"Rows: {len(df)}, Columns: {len(df.columns)}")

    print("Writing CSV...")
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"Conversion complete → {OUTPUT_PATH}")


if __name__ == "__main__":
    convert_parquet_to_csv()
