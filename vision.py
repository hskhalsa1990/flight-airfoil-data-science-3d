"""Small convolutional neural network in NumPy for handwritten digits.

    python vision.py                 # train and report test accuracy
    python vision.py digit.png       # also read one image (single digit)
"""
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def windows(x):  # (n, 8, 8) -> (n, 36, 9): every 3x3 patch
    return sliding_window_view(x, (3, 3), axis=(1, 2)).reshape(len(x), 36, 9)


def forward(p, patches):
    conv = patches @ p["k"] + p["kb"]
    hidden = np.maximum(conv, 0).reshape(len(patches), -1)
    logits = hidden @ p["w"] + p["b"]
    logits -= logits.max(1, keepdims=True)
    prob = np.exp(logits)
    return conv, hidden, prob / prob.sum(1, keepdims=True)


def train(x, y, filters=8, epochs=30, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    p = {"k": rng.normal(0, 0.3, (9, filters)), "kb": np.zeros(filters),
         "w": rng.normal(0, 0.05, (36 * filters, 10)), "b": np.zeros(10)}
    patches = windows(x)
    for _ in range(epochs):
        for i in np.array_split(rng.permutation(len(x)), len(x) // 32):
            conv, hidden, prob = forward(p, patches[i])
            prob[np.arange(len(i)), y[i]] -= 1
            d = prob / len(i)
            back = (d @ p["w"].T).reshape(conv.shape) * (conv > 0)
            grads = {"w": hidden.T @ d, "b": d.sum(0),
                     "k": np.einsum("npk,npf->kf", patches[i], back), "kb": back.sum((0, 1))}
            for name in p:
                p[name] -= lr * grads[name]
    return p


def read_image(path):
    """Grayscale, make the digit light on dark, shrink to 8x8 like the training data."""
    import cv2
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Cannot read {path}")
    if img.mean() > 127:
        img = 255 - img
    small = cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA)
    return small[None] / max(int(small.max()), 1)


def run():
    d = load_digits()
    x_tr, x_te, y_tr, y_te = train_test_split(d.images / 16, d.target, test_size=0.25,
                                              stratify=d.target, random_state=0)
    p = train(x_tr, y_tr)
    acc = (forward(p, windows(x_te))[2].argmax(1) == y_te).mean()
    return p, acc


if __name__ == "__main__":
    params, accuracy = run()
    print(f"Test accuracy: {accuracy:.3f}")
    if len(sys.argv) > 1:
        print("Predicted digit:", forward(params, windows(read_image(sys.argv[1])))[2].argmax())
