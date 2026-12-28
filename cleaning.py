"""Basic data cleaning for any DataFrame."""
import pandas as pd


def clean(df):
    """Trim text, drop duplicate rows and empty columns, fill gaps (median / 'unknown')."""
    df = df.copy()
    text = [c for c in df if pd.api.types.is_string_dtype(df[c])]
    for c in text:
        df[c] = df[c].str.strip().replace("", None)
    df = df.dropna(axis=1, how="all").drop_duplicates()
    for c in df:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(df[c].median())
        else:
            df[c] = df[c].fillna("unknown")
    return df
