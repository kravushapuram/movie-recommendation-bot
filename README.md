# Movie Recommendation Bot

## Project Overview
This repository contains a Python-based movie recommendation system. The goal is to ingest raw movie metadata, extract and engineer features, compute embeddings, and ultimately provide recommendations based on user preferences or item similarity. The project leverages data from The Movie Database (TMDb) and includes scripts for preprocessing, feature engineering, and a recommender module.

### Key Components
- **Data ingestion:** JSON files from TMDb in `data/raw/` are parsed and combined.
- **Preprocessing:** `src/preprocessing.py` cleans and structures the data.
- **Feature Engineering:** `src/feature_engineering.py` creates numerical/text features and embeddings; processed outputs are stored in `data/processed`.
- **Recommender:** `src/recommender.py` contains the logic to generate movie suggestions using embeddings stored in `movie_embeddings.npy`.
- **Utilities:** Additional scripts like `tmdb_ingestion.py` and `save_missing_keywords.py` support data handling.
- **Tests:** `src/test_movie_id.py` ensures ID-related functions behave correctly.

## Current Step: Git Ignore Update

### Overview
The `.gitignore` file has been updated as part of project setup to ensure that raw data isn't accidentally tracked by Git. This step helps keep the repository clean and avoids unnecessarily large or sensitive files in version control.

### Changes Made
- Added a comment explaining that `data/` contains various datasets used by the project.
- Explicitly ignored the `data/raw/` directory, which holds ingestion data that is large and can be regenerated.

### Why This Matters
- **Performance:** Large raw files can slow down Git operations and bloat the repository history.
- **Privacy/Secrets:** Raw data may include sensitive information not meant for public sharing.
- **Reproducibility:** Data in `data/raw/` can be recreated through ingestion scripts, so there's no need to store it in version control.

### Next Steps
1. Run any data ingestion scripts to populate `data/raw/` locally.
2. Continue implementing feature engineering and recommendation logic in `src/`.
3. Commit other project files to Git once further development is complete.

---
*This README provides a running log of project configuration and development milestones.*