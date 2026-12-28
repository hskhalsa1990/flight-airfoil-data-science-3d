"""Data quality report, unusual-customer detection and flight model evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

import models


def quality(df):
    """One row per column: type, missing %, unique values, min and max."""
    num = df.select_dtypes("number")
    return pd.DataFrame({"type": df.dtypes.astype(str), "missing_pct": df.isna().mean() * 100,
                         "unique": df.nunique(), "min": num.min(), "max": num.max()}).round(2)


def unusual_customers(share=0.02):
    df = pd.read_csv(models.DATA / "retail_data.csv", index_col="CustomerID")
    num = df.select_dtypes("number")
    num = num.fillna(num.median())
    forest = IsolationForest(contamination=share, random_state=0).fit(num)
    out = num.assign(score=forest.score_samples(num))
    return out[forest.predict(num) == -1].sort_values("score")


def evaluate_flights(out, sample=20000):
    """Pick the threshold on validation data, report on a separate test set."""
    X, y = models.load_flights(sample)
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y,
                                                      random_state=0)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25,
                                                      stratify=y_rest, random_state=0)
    model = HistGradientBoostingClassifier(learning_rate=0.05, random_state=0).fit(X_train, y_train)
    p_val = model.predict_proba(X_val)[:, 1]
    best = max(np.arange(0.05, 0.6, 0.01), key=lambda t: f1_score(y_val, p_val >= t))
    p_test = model.predict_proba(X_test)[:, 1]
    rows = {t: {"precision": precision_score(y_test, p_test >= t, zero_division=0),
                "recall": recall_score(y_test, p_test >= t),
                "f1": f1_score(y_test, p_test >= t)} for t in (0.5, round(float(best), 2))}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_test, p_test, ax=a)
    ConfusionMatrixDisplay.from_predictions(y_test, p_test >= best, ax=b)
    fig.tight_layout()
    fig.savefig(out / "flights_evaluation.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows).T.rename_axis("threshold")
