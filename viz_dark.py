"""python viz_dark.py  ->  three dark-theme rotating 3D GIFs"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import models
from viz import DOCS, new_axes, spin


def delay_surface():
    model = HistGradientBoostingClassifier(learning_rate=0.05, random_state=0)
    model.fit(*models.load_flights())
    hours, miles = np.meshgrid(np.arange(6, 22), np.linspace(100, 2500, 30))
    minutes = (40 + miles / 8).astype(int).ravel()
    arrive = hours.ravel() * 60 + minutes
    X = pd.DataFrame({"DayofMonth": 15, "DayOfWeek": 1,
                      "CRSDepTime": hours.ravel() * 100,
                      "CRSArrTime": arrive // 60 % 24 * 100 + arrive % 60,
                      "CRSElapsedTime": minutes, "Distance": miles.ravel()})
    z = model.predict_proba(X[models.FLIGHT_FEATURES])[:, 1].reshape(hours.shape) * 100
    fig, ax = new_axes("Delay chance (15 January)",
                       ["departure hour", "distance (miles)", "chance (%)"])
    ax.plot_surface(hours, miles, z, cmap="plasma")
    spin(fig, ax, "dark_delay_surface")


def boxes(name, title, items):
    """items: (label, width, depth, height, colour) placed left to right."""
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    ax.set_title(title)
    x = 0
    for label, w, d, h, colour in items:
        ax.bar3d(x, -d / 2, -h / 2, w, d, h, color=colour, alpha=0.8)
        ax.text(x + w / 2, 0, h / 2 + 0.6, label, ha="center", fontsize=8)
        x += w + 1.2
    ax.set_xlim(0, x)
    ax.set_ylim(-x / 2, x / 2)
    ax.set_zlim(-x / 2, x / 2)
    ax.set_axis_off()
    spin(fig, ax, name)


def main():
    DOCS.mkdir(exist_ok=True)
    with plt.style.context("dark_background"):
        delay_surface()
        boxes("dark_cnn", "CNN in vision.py",
              [("input 8x8", .3, 4, 4, "cyan"), ("8 filters 6x6", 1.6, 3, 3, "magenta"),
               ("288 values", .5, .5, 5, "orange"), ("10 digits", .5, .5, 2.5, "lime")])
        boxes("dark_pipeline", "Training pipeline",
              [("CSV", 1, 1.5, 1.5, "cyan"), ("impute", 1, 1.5, 1.5, "magenta"),
               ("5-fold CV", 1, 1.5, 1.5, "orange"), ("best model", 1, 1.5, 1.5, "lime")])


if __name__ == "__main__":
    main()
