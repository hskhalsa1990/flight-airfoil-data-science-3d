"""python xgb_model.py [--cuda]   XGBoost on flight delays (pip install -r requirements-extra.txt)"""
import sys

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import models

X, y = models.load_flights()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, tree_method="hist",
                      device="cuda" if "--cuda" in sys.argv else "cpu")
model.fit(X_tr, y_tr)
print(f"ROC-AUC: {roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]):.3f}")
