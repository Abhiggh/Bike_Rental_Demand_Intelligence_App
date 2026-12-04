"""Dataset loading and lightweight analytics utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

NUMERIC_COLUMNS = [
    "yr",
    "mnth",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
]

CATEGORICAL_COLUMNS = ["season", "holiday", "workingday", "weathersit"]


def load_rental_data(path: str | Path) -> pd.DataFrame:
    """Load and clean the historical hourly rental dataset.

    The source file uses '?' as a missing-value marker. Numeric fields are
    converted to numeric values and median-imputed; categorical fields are
    mode-imputed, following the project's notebook workflow.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Keep data/Dataset.csv in the project."
        )

    df = pd.read_csv(path).replace("?", pd.NA)
    required = {"dteday", "cnt", *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["dteday"] = pd.to_datetime(df["dteday"], format="%d-%m-%Y", errors="coerce")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        median = df[column].median()
        df[column] = df[column].fillna(median)

    for column in CATEGORICAL_COLUMNS:
        mode = df[column].mode(dropna=True)
        if mode.empty:
            raise ValueError(f"Cannot impute categorical column '{column}'.")
        df[column] = df[column].fillna(mode.iloc[0]).astype(str)

    df["cnt"] = pd.to_numeric(df["cnt"], errors="coerce")
    df = df.dropna(subset=["dteday", "cnt"]).copy()
    df["yr"] = df["yr"].astype(int)
    df["mnth"] = df["mnth"].astype(int)
    return df.sort_values("dteday").reset_index(drop=True)


def dataset_summary(df: pd.DataFrame) -> dict[str, int | str]:
    """Return simple, presentation-safe dataset facts."""
    return {
        "records": int(len(df)),
        "attributes": 17,
        "start_date": df["dteday"].min().strftime("%b %Y"),
        "end_date": df["dteday"].max().strftime("%b %Y"),
        "duplicate_rows": int(df.duplicated().sum()),
    }
