"""Data loading, cleaning, and document formatting for the Movie Knowledge RAG Chatbot.

Note: This project uses an original, curated sample dataset (`movie_dataset.csv`)
created specifically for educational RAG demonstration and testing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "title",
    "release_year",
    "genre",
    "director",
    "plot_summary",
)

OPTIONAL_STRING_DEFAULTS: dict[str, str] = {
    "cast": "Not specified",
    "language": "Not specified",
    "country": "Not specified",
    "awards": "None listed",
}


def load_movie_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the movie CSV dataset into a Pandas DataFrame."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Movie dataset CSV not found at: {path}")
    return pd.read_csv(path)


def clean_movie_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean missing values and duplicate rows from the movie dataset.

    Returns a tuple of (cleaned_dataframe, cleaning_stats).
    """
    cleaned = df.copy()
    raw_rows = len(cleaned)

    # Trim surrounding whitespace on text columns and turn blank strings into NA.
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].apply(
            lambda val: val.strip() if isinstance(val, str) else val
        )
        cleaned[col] = cleaned[col].replace("", pd.NA)

    # 1. Remove exact duplicate rows.
    before_exact = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_duplicates_removed = before_exact - len(cleaned)

    # 2. Drop records missing any required field.
    available_required = [col for col in REQUIRED_COLUMNS if col in cleaned.columns]
    before_missing = len(cleaned)
    cleaned = cleaned.dropna(subset=available_required)
    missing_required_removed = before_missing - len(cleaned)

    # 3. Coerce numeric columns cleanly.
    cleaned["release_year"] = pd.to_numeric(cleaned["release_year"], errors="coerce")
    before_year = len(cleaned)
    cleaned = cleaned.dropna(subset=["release_year"])
    missing_required_removed += before_year - len(cleaned)
    cleaned["release_year"] = cleaned["release_year"].astype(int)

    if "runtime_minutes" in cleaned.columns:
        cleaned["runtime_minutes"] = (
            pd.to_numeric(cleaned["runtime_minutes"], errors="coerce")
            .fillna(0)
            .astype(int)
        )

    if "rating" in cleaned.columns:
        cleaned["rating"] = (
            pd.to_numeric(cleaned["rating"], errors="coerce").fillna(0.0).astype(float)
        )

    # 4. Remove duplicate movies that share the same normalized title and release year.
    cleaned["_norm_title"] = cleaned["title"].astype(str).str.lower().str.strip()
    before_title_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["_norm_title", "release_year"], keep="first")
    title_year_duplicates_removed = before_title_dup - len(cleaned)
    cleaned = cleaned.drop(columns=["_norm_title"])

    # 5. Fill missing optional string metadata.
    missing_optional_filled = 0
    for col, default_val in OPTIONAL_STRING_DEFAULTS.items():
        if col in cleaned.columns:
            missing_count = int(cleaned[col].isna().sum())
            missing_optional_filled += missing_count
            cleaned[col] = cleaned[col].fillna(default_val)

    cleaned = cleaned.reset_index(drop=True)

    stats = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "title_year_duplicates_removed": title_year_duplicates_removed,
        "missing_required_removed": missing_required_removed,
        "missing_optional_filled": missing_optional_filled,
        "clean_rows": len(cleaned),
    }
    return cleaned, stats


def record_to_document(row: pd.Series) -> str:
    """Convert a single cleaned movie row into a searchable text document."""
    runtime = f"{row['runtime_minutes']} minutes" if row.get("runtime_minutes", 0) else "Not specified"
    rating = f"{row['rating']:.1f}/10" if row.get("rating", 0.0) else "Not specified"

    return (
        f"Title: {row['title']}\n"
        f"Release Year: {row['release_year']}\n"
        f"Genre: {row['genre']}\n"
        f"Director: {row['director']}\n"
        f"Cast: {row.get('cast', 'Not specified')}\n"
        f"Runtime: {runtime}\n"
        f"Language: {row.get('language', 'Not specified')}\n"
        f"Country: {row.get('country', 'Not specified')}\n"
        f"Rating: {rating}\n"
        f"Awards: {row.get('awards', 'None listed')}\n"
        f"Plot Summary: {row['plot_summary']}"
    )


def build_movie_documents(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build structured document dicts from a cleaned movie DataFrame."""
    documents: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        movie_id = int(row["movie_id"]) if "movie_id" in row and pd.notna(row["movie_id"]) else idx + 1
        documents.append(
            {
                "movie_id": movie_id,
                "title": str(row["title"]),
                "release_year": int(row["release_year"]),
                "director": str(row["director"]),
                "genre": str(row["genre"]),
                "text": record_to_document(row),
            }
        )
    return documents


def load_and_prepare_documents(
    csv_path: str | Path = "movie_dataset.csv",
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, int]]:
    """Load, clean, and convert the movie CSV dataset into searchable documents."""
    raw_df = load_movie_dataset(csv_path)
    cleaned_df, stats = clean_movie_dataset(raw_df)
    documents = build_movie_documents(cleaned_df)
    return cleaned_df, documents, stats
