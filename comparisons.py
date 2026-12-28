"""python comparisons.py  ->  comparison tables (printed as Markdown) and a dark 3D chart"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_flights import all_gases
from viz import DOCS, new_axes, spin

DISTANCES = [500, 1000, 2000]
# Assumed share of unburned hydrocarbons (HC) by mass; these are part of HC, not extra to it.
HC_SPECIES = {"formaldehyde": 0.12, "acetaldehyde": 0.04, "benzene": 0.017}


def gas_table():
    data = {d: all_gases(d) for d in DISTANCES}
    for row in data.values():
        row.update({f"of HC: {n}": row["HC"] * s for n, s in HC_SPECIES.items()})
    lines = ["| Gas (kg) | " + " | ".join(f"{d} mi" for d in DISTANCES) + " |",
             "|---|" + "---:|" * len(DISTANCES)]
    lines += [f"| {g} | " + " | ".join(f"{data[d][g]:,.2f}" for d in DISTANCES) + " |"
              for g in data[DISTANCES[0]]]
    return "\n".join(lines)


def chart():
    names = ["CO2", "H2O", "NOx", "CO", "SO2", "HC"]
    fig, ax = new_axes("Gases by distance", ["", "miles", "log10 kg + 1"])
    for j, (d, colour) in enumerate(zip(DISTANCES, ["cyan", "magenta", "orange"])):
        values = all_gases(d)
        heights = np.log10([values[n] for n in names]) + 1
        ax.bar3d(np.arange(len(names)), j, 0, 0.5, 0.5, heights, color=colour)
    ax.set_xticks(np.arange(len(names)) + 0.25, names, fontsize=7)
    ax.set_yticks(np.arange(3) + 0.25, DISTANCES, fontsize=7)
    spin(fig, ax, "dark_compare")


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    with plt.style.context("dark_background"):
        chart()
    print(gas_table())
