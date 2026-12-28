"""python tree.py  ->  pandas summary and a readable decision tree for flight delays"""
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

import models


def run():
    X, y = models.load_flights()
    by_day = y.groupby(X["DayOfWeek"]).mean().rename("delay_rate")  # pandas groupby
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, random_state=0).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, tree.predict_proba(X_te)[:, 1])
    return by_day, export_text(tree, feature_names=list(X.columns)), auc


if __name__ == "__main__":
    by_day, rules, auc = run()
    print(by_day.round(3), rules, f"ROC-AUC: {auc:.3f}", sep="\n\n")
