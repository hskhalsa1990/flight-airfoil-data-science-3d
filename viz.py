"""python viz.py  ->  rotating 3D GIFs and interactive_3d.html"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

import models

DOCS = Path(".")


def spin(fig, ax, name):
    anim = FuncAnimation(fig, lambda a: ax.view_init(22, a), frames=range(0, 360, 6))
    anim.save(DOCS / f"{name}.gif", writer=PillowWriter(fps=12), dpi=80)
    plt.close(fig)


def new_axes(title, labels):
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    ax.set(title=title, xlabel=labels[0], ylabel=labels[1], zlabel=labels[2])
    return fig, ax


def main():
    DOCS.mkdir(exist_ok=True)
    X, y = models.load_airfoil()
    _, best = models.airfoil()
    f, u = X.columns[0], X.columns[3]

    # Model surface: frequency x velocity, other inputs held at their medians.
    gf, gu = np.meshgrid(np.linspace(np.log10(X[f].min()), np.log10(X[f].max()), 40),
                         np.linspace(X[u].min(), X[u].max(), 40))
    grid = pd.DataFrame({c: np.full(gf.size, X[c].median()) for c in X.columns})
    grid[f], grid[u] = 10 ** gf.ravel(), gu.ravel()
    z = best.predict(grid).reshape(gf.shape)
    labels = ["log10 frequency (Hz)", "velocity (m/s)", "sound (dB)"]
    fig, ax = new_axes("Airfoil: predicted sound surface", labels)
    ax.plot_surface(gf, gu, z, cmap="viridis")
    spin(fig, ax, "airfoil_surface")

    profile, seg, _ = models.segments()
    df = pd.read_csv(models.DATA / "retail_data.csv", index_col="CustomerID")
    cols = ["n_orders", "total_items", "total_spent"]
    pts = np.log10(1 + df[cols].clip(lower=0))
    seg_labels = [f"log10 {c}" for c in cols]
    fig, ax = new_axes("Customer segments", seg_labels)
    ax.scatter(*pts.values.T, c=seg.values, cmap="coolwarm", s=5)
    spin(fig, ax, "segments_3d")

    traces = [
        [{"type": "surface", "x": gf.tolist(), "y": gu.tolist(), "z": z.tolist()}],
        [{"type": "scatter3d", "mode": "markers", "x": pts[cols[0]].tolist(),
          "y": pts[cols[1]].tolist(), "z": pts[cols[2]].tolist(),
          "marker": {"size": 2, "color": seg.tolist()}}],
    ]
    plots = [("Airfoil sound surface", traces[0], labels),
             ("Customer segments", traces[1], seg_labels)]
    body = "".join(
        f'<h2>{t}</h2><div id="p{i}" style="height:80vh"></div><script>Plotly.newPlot("p{i}",'
        f'{json.dumps(d)},{{scene:{{xaxis:{{title:{{text:"{a}"}}}},yaxis:{{title:{{text:"{b}"}}}},'
        f'zaxis:{{title:{{text:"{c}"}}}}}},margin:{{l:0,r:0,t:0,b:0}}}},{{responsive:true}})</script>'
        for i, (t, d, (a, b, c)) in enumerate(plots))
    (DOCS / "interactive_3d.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>3D explorer</title><script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/'
        'plotly.min.js"></script>' + body, encoding="utf-8")


if __name__ == "__main__":
    main()
