# Content-Based Movie Recommendation Engine (`movie_recommender.py`)

A reproducible Python movie recommendation engine built with **Pandas** and **Scikit-learn** that suggests similar films using TF-IDF text vectorization and cosine similarity.

## Features
- **Content-Based Filtering:** Combines movie metadata (`genres`, `keywords`, `director`, `overview`, or language/cast fields) into TF-IDF feature vectors.
- **Cosine Similarity Ranking:** Computes pairwise similarity against all movies in the dataset, excludes the queried title itself, and returns the top-N matches.
- **Exact & Partial Title Matching:** Supports case-insensitive lookup so users can search titles easily.
- **Graceful Error Handling:** Validates CSV paths, missing columns, blank inputs, and unknown movie names without crashing.

## Files
- `movie_recommender.py` — Main recommendation script
- `movies.csv` — Sample documented movie dataset

## Prerequisites
- Python 3.10+
- Install dependencies:
  ```bash
  pip install pandas scikit-learn
