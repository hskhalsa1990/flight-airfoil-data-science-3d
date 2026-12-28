"""python viz_chem.py  ->  dark rotating 3D: dodecane molecule, gases, gradient descent"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from emissions import emissions
from viz import DOCS, new_axes, spin


def molecule():
    """Schematic C12H26: zig-zag carbon chain with hydrogens (not to scale)."""
    c = np.array([[i * 1.26, 0.45 * (-1) ** i, 0] for i in range(12)])
    bonds = [(c[i], c[i + 1]) for i in range(11)]
    hydrogens = []
    for i, atom in enumerate(c):
        side = (-1) ** i
        offsets = [(0, side * 0.63, 0.89), (0, side * 0.63, -0.89)]
        if i in (0, 11):
            offsets.append((-1.09 if i == 0 else 1.09, 0, 0))
        for off in offsets:
            hydrogens.append(atom + off)
            bonds.append((atom, atom + off))
    h = np.array(hydrogens)
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    ax.set_title("Dodecane C12H26 (schematic)")
    for a, b in bonds:
        ax.plot(*zip(a, b), color="gray", lw=2)
    ax.scatter(*c.T, s=120, color="deepskyblue", label="carbon")
    ax.scatter(*h.T, s=45, color="white", label="hydrogen")
    mid = c[:, 0].mean()
    ax.set(xlim=(mid - 7, mid + 7), ylim=(-7, 7), zlim=(-7, 7))
    ax.legend(loc="lower left")
    ax.set_axis_off()
    spin(fig, ax, "dark_molecule")
    return len(c), len(h)


def gases():
    data = emissions(1000)
    fig, ax = new_axes("Exhaust gases, 1000 mile flight", ["", "", "log10 kg + 3"])
    colours = plt.cm.rainbow(np.linspace(0, 1, len(data)))
    x = np.arange(len(data))
    ax.bar3d(x, 0, 0, 0.6, 0.6, np.log10(list(data.values())) + 3, color=colours)
    ax.set_xticks(x + 0.3, list(data), fontsize=7)
    ax.set_yticks([])
    spin(fig, ax, "dark_gases")


def descent():
    g = np.linspace(-3, 3, 40)
    x, y = np.meshgrid(g, g)
    fig, ax = new_axes("Gradient descent on a loss surface", ["w1", "w2", "loss"])
    ax.plot_surface(x, y, x**2 + 3 * y**2, cmap="cool", alpha=0.6)
    w = [np.array([-2.8, 2.5])]
    for _ in range(25):
        w.append(w[-1] - 0.1 * w[-1] * [2, 6])
    w = np.array(w)
    ax.plot(w[:, 0], w[:, 1], w[:, 0] ** 2 + 3 * w[:, 1] ** 2 + 0.5, "o-", color="yellow")
    spin(fig, ax, "dark_descent")


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    with plt.style.context("dark_background"):
        assert molecule() == (12, 26)
        gases()
        descent()
