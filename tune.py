"""python tune.py flights|airfoil  ->  search boosting settings, report on held-out data"""
import argparse

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, train_test_split

import models

SPACE = {"learning_rate": [0.02, 0.05, 0.1, 0.2], "max_leaf_nodes": [15, 31, 63, 127],
         "max_iter": [100, 200, 400], "min_samples_leaf": [5, 20, 50]}


def tune(task, n_iter=20):
    flights = task == "flights"
    X, y = models.load_flights() if flights else models.load_airfoil()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0,
                                              stratify=y if flights else None)
    cls = HistGradientBoostingClassifier if flights else HistGradientBoostingRegressor
    scoring = "roc_auc" if flights else "r2"
    base = cls(random_state=0).fit(X_tr, y_tr)
    search = RandomizedSearchCV(cls(random_state=0), SPACE, n_iter=n_iter, cv=3,
                                scoring=scoring, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
    from sklearn.metrics import get_scorer
    score = get_scorer(scoring)
    return {"metric": scoring, "default": score(base, X_te, y_te),
            "tuned": score(search, X_te, y_te), "settings": search.best_params_}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["flights", "airfoil"])
    print(tune(ap.parse_args().task))
