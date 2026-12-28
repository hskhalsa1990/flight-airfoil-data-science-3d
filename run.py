"""Usage: python run.py [flights|airfoil|segments|all]"""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

import models

OUT = Path("outputs")


def supervised(name):
    table, best = getattr(models, name)()
    print(f"\n== {name} ==\n{table.round(3)}")
    table.to_csv(OUT / f"{name}_scores.csv")
    joblib.dump(best, OUT / f"{name}_model.joblib")
    X, y = getattr(models, f"load_{name}")()
    # Computed on training data: shows what the model uses, not how well it generalises.
    imp = permutation_importance(best, X, y, n_repeats=3, random_state=0)
    order = imp.importances_mean.argsort()
    plt.figure(figsize=(8, 4))
    plt.barh(X.columns[order], imp.importances_mean[order])
    plt.title(f"{name}: feature importance")
    plt.tight_layout()
    plt.savefig(OUT / f"{name}_importance.png", dpi=150)
    plt.close()


def segments():
    profile, labels, scores = models.segments()
    print(f"\n== segments ==\n{profile.T.round(1)}\nsilhouette: "
          f"{ {k: round(float(v), 3) for k, v in scores.items()} }")
    profile.to_csv(OUT / "segment_profile.csv")
    labels.to_csv(OUT / "customer_segments.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?", default="all",
                    choices=["flights", "airfoil", "segments", "all"])
    task = ap.parse_args().task
    OUT.mkdir(exist_ok=True)
    for name in ["flights", "airfoil"]:
        if task in (name, "all"):
            supervised(name)
    if task in ("segments", "all"):
        segments()
