"""Predict from a CSV with a saved model (run `python run.py` first).

    python predict.py airfoil data/airfoil.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

import models

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["flights", "airfoil"])
    ap.add_argument("csv")
    args = ap.parse_args()
    path = Path("outputs") / f"{args.task}_model.joblib"
    if not path.exists():
        raise SystemExit(f"No model. Run: python run.py {args.task}")
    model = joblib.load(path)
    df = pd.read_csv(args.csv)
    features = (models.FLIGHT_FEATURES if args.task == "flights"
                else list(models.load_airfoil()[0].columns))
    missing = [c for c in features if c not in df]
    if missing:
        raise SystemExit(f"Missing columns: {missing}")
    if args.task == "flights":
        df["delay_probability"] = model.predict_proba(df[features])[:, 1]
    else:
        df["predicted_db"] = model.predict(df[features])
    out = Path("outputs") / f"{args.task}_predictions.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
