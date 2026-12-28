"""Flight delay classification, airfoil regression and customer segmentation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent
# flights08.csv covers January only, so month is not a usable feature.
# Only schedule information: delay/taxi columns are known after departure (leakage).
FLIGHT_FEATURES = ["DayofMonth", "DayOfWeek", "CRSDepTime", "CRSArrTime",
                   "CRSElapsedTime", "Distance"]


def load_flights(sample=20000):
    df = pd.read_csv(DATA / "flights08.csv").dropna(subset=["ArrDelay"])
    df = df.sample(min(sample, len(df)), random_state=0)
    return df[FLIGHT_FEATURES], (df["ArrDelay"] > 15).astype(int)


def load_airfoil():
    df = pd.read_csv(DATA / "airfoil.csv")
    return df.iloc[:, :-1], df.iloc[:, -1]


def compare(models, X, y, cv, scoring):
    """Cross-validate each model; return (table sorted best first, fitted best model)."""
    rows = {}
    for name, model in models.items():
        res = cross_validate(make_pipeline(SimpleImputer(), model), X, y, cv=cv, scoring=scoring)
        rows[name] = {s: res[f"test_{s}"].mean() for s in scoring}
    table = pd.DataFrame(rows).T.sort_values(scoring[0], ascending=False)
    best = make_pipeline(SimpleImputer(), models[table.index[0]]).fit(X, y)
    return table, best


def flights(sample=20000):
    X, y = load_flights(sample)
    models = {
        "baseline": DummyClassifier(),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(100, min_samples_leaf=20, n_jobs=-1, random_state=0),
        "boosting": HistGradientBoostingClassifier(learning_rate=0.05, random_state=0),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return compare(models, X, y, cv, ["roc_auc", "average_precision", "accuracy"])


def airfoil():
    X, y = load_airfoil()
    models = {
        "baseline": DummyRegressor(),
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(200, n_jobs=-1, random_state=0),
        "boosting": HistGradientBoostingRegressor(max_iter=500, random_state=0),
    }
    cv = KFold(5, shuffle=True, random_state=0)
    return compare(models, X, y, cv, ["r2", "neg_mean_absolute_error"])


def segments(k_range=range(2, 7)):
    """K-means on retail customers; k chosen by silhouette score."""
    df = pd.read_csv(DATA / "retail_data.csv", index_col="CustomerID")
    num = df.select_dtypes("number")
    logged = np.sign(num) * np.log1p(num.abs())  # tame heavy tails
    X = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(logged)
    runs = {k: KMeans(k, n_init=10, random_state=0).fit_predict(X) for k in k_range}
    scores = {k: silhouette_score(X, labels) for k, labels in runs.items()}
    k = max(scores, key=scores.get)
    labels = pd.Series(runs[k], index=df.index, name="segment")
    profile = num.groupby(labels).median()
    profile["customers"] = labels.value_counts()
    return profile, labels, scores
