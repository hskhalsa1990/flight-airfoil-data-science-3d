"""Train:  python predictive_model.py   (needs the real kick.csv, see README)
Predict: predict(dataframe_without_state)"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

HERE = Path(__file__).resolve().parent
MODEL = HERE / "predictive_model.joblib"
COUNTRIES = ["US", "GB", "CA", "AU", "DE", "FR", "IT", "NL", "ES", "SE"]


def features(kick):
    """Use only information available when a campaign launches."""
    out = pd.DataFrame(index=kick.index)
    out["goal_usd"] = np.log1p(kick["goal"] * kick["static_usd_rate"])
    out["duration"] = kick["deadline"] - kick["launched_at"]
    out["preparation"] = kick["launched_at"] - kick["created_at"]
    out["launch_month"] = pd.to_datetime(kick["launched_at"], unit="s").dt.month
    out["name_length"] = kick["name"].fillna("").str.len()
    out["blurb_length"] = kick["blurb"].fillna("").str.len()
    out["country"] = kick["country"].map({c: i for i, c in enumerate(COUNTRIES)}).fillna(-1)
    return out


def train(kick, path=MODEL):
    X, y = features(kick), (kick["state"] == "successful").astype(int)
    model = HistGradientBoostingClassifier(random_state=0)
    scores = cross_val_score(model, X, y, cv=5)
    joblib.dump(model.fit(X, y), path)
    return scores.mean()


def predict(kick, path=MODEL):
    return joblib.load(path).predict(features(kick))


if __name__ == "__main__":
    if not (HERE / "kick.csv").exists():
        raise SystemExit("kick.csv is not included. Put the real file next to this script.")
    data = pd.read_csv(HERE / "kick.csv", low_memory=False)
    if "state" not in data:
        raise SystemExit("kick.csv is only a Git LFS pointer. Get the real file first.")
    print(f"CV accuracy: {train(data):.4f}")
