import argparse
import ast
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _parse_json_names(value: object) -> str:
    """Extract 'name' fields from TMDB JSON-like string columns."""
    if not isinstance(value, str) or not value.strip():
        return ""
    try:
        items = ast.literal_eval(value)
        if isinstance(items, list):
            return " ".join(str(item.get("name", "")) for item in items if isinstance(item, dict))
    except (ValueError, SyntaxError):
        pass
    return value


def load_tmdb_dataset(csv_path: str) -> pd.DataFrame:
    """Load TMDB movies CSV and build a combined text field for TF-IDF."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"title", "overview"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain at least {required}; found {list(df.columns)}")

    df = df.dropna(subset=["title"]).drop_duplicates(subset=["title"]).reset_index(drop=True)
    genres = df["genres"].apply(_parse_json_names) if "genres" in df.columns else ""
    keywords = df["keywords"].apply(_parse_json_names) if "keywords" in df.columns else ""
    overview = df["overview"].fillna("").astype(str)

    df["combined_features"] = (
        overview + " "
        + (genres if isinstance(genres, str) else genres) + " "
        + (keywords if isinstance(keywords, str) else keywords)
    ).str.strip()
    return df


def recommend(title: str, df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame | None:
    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
    tfidf = vectorizer.fit_transform(df["combined_features"])

    matches = df[df["title"].str.lower() == title.strip().lower()]
    if matches.empty:
        matches = df[df["title"].str.lower().str.contains(title.strip().lower(), regex=False, na=False)]
    if matches.empty:
        return None

    idx = matches.index[0]
    scores = cosine_similarity(tfidf[idx], tfidf).flatten()
    scores[idx] = -1.0  # exclude the queried movie itself
    top_idx = scores.argsort()[::-1][:top_n]

    out = df.loc[top_idx, ["title"]].copy()
    out["similarity"] = scores[top_idx].round(4)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="tmdb_5000_movies.csv", help="Path to downloaded movie CSV")
    parser.add_argument("--title", required=False, help="Movie title to query (omit for interactive mode)")
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    movies_df = load_tmdb_dataset(args.csv)

    if args.title:
        recs = recommend(args.title, movies_df, top_n=args.top_n)
        print("No match found." if recs is None else recs.to_string(index=False))
    else:
        while True:
            title = input("Enter a movie title (or 'exit'): ").strip()
            if not title:
                print("Warning: Input cannot be empty.")
                continue
            if title.lower() in {"exit", "quit"}:
                break
            recs = recommend(title, movies_df, top_n=args.top_n)
            print(f"No match found for '{title}'." if recs is None else recs.to_string(index=False))
