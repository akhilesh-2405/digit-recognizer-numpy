"""A small neural network written with NumPy only (no ML libraries).

Architecture: 64 pixels -> hidden layer (ReLU) -> 10 digits (softmax).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMG = 8


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def split(X: np.ndarray, y: np.ndarray, seed: int = 0) -> list[np.ndarray]:
    """70% train / 15% validation / 15% test -> [Xtr, ytr, Xva, yva, Xte, yte]."""
    idx = np.random.default_rng(seed).permutation(len(X))
    a, b = int(0.7 * len(X)), int(0.85 * len(X))
    return [arr[part] for part in (idx[:a], idx[a:b], idx[b:]) for arr in (X, y)]


def shift(images: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Move (N, 8, 8) images by dx, dy pixels, filling the gap with zeros."""
    out = np.zeros_like(images)
    sy, dy_ = slice(max(-dy, 0), IMG + min(-dy, 0)), slice(max(dy, 0), IMG + min(dy, 0))
    sx, dx_ = slice(max(-dx, 0), IMG + min(-dx, 0)), slice(max(dx, 0), IMG + min(dx, 0))
    out[:, dy_, dx_] = images[:, sy, sx]
    return out


def center(img: np.ndarray) -> np.ndarray:
    """Shift an 8x8 drawing so its centre of mass sits in the middle."""
    total = img.sum()
    if total == 0:
        return img
    ys, xs = np.indices(img.shape)
    cy, cx = (ys * img).sum() / total, (xs * img).sum() / total
    return shift(img[None], round(3.5 - cx), round(3.5 - cy))[0]


def load_digits(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the 8x8 digits and centre each one, exactly as the API does for drawings."""
    data = np.loadtxt(path, delimiter=",")
    X = np.array([center(img.reshape(IMG, IMG)).ravel() for img in data[:, :-1] / 16.0])
    return X, data[:, -1].astype(int)


class NeuralNetwork:
    def __init__(self, hidden: int = 64, seed: int = 0, params: dict | None = None):
        if params is None:
            rng = np.random.default_rng(seed)
            params = {  # He initialisation suits ReLU
                "W1": rng.normal(0, np.sqrt(2 / 64), (64, hidden)), "b1": np.zeros(hidden),
                "W2": rng.normal(0, np.sqrt(2 / hidden), (hidden, 10)), "b2": np.zeros(10),
            }
        self.p = params

    def forward(self, X: np.ndarray):
        z1 = X @ self.p["W1"] + self.p["b1"]
        h = relu(z1)
        return z1, h, softmax(h @ self.p["W2"] + self.p["b2"])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[2]

    def loss_and_grads(self, X, y, l2: float = 0.0):
        """Cross-entropy loss (+ L2 penalty) and its gradients via backpropagation."""
        n, p = len(y), self.p
        z1, h, probs = self.forward(X)
        loss = -np.mean(np.log(probs[np.arange(n), y] + 1e-12))
        loss += 0.5 * l2 * (np.sum(p["W1"] ** 2) + np.sum(p["W2"] ** 2))
        d2 = probs.copy()
        d2[np.arange(n), y] -= 1
        d2 /= n
        dz1 = (d2 @ p["W2"].T) * (z1 > 0)  # (z1 > 0) is the ReLU derivative
        grads = {"W2": h.T @ d2 + l2 * p["W2"], "b2": d2.sum(0),
                 "W1": X.T @ dz1 + l2 * p["W1"], "b1": dz1.sum(0)}
        return loss, grads

    def evaluate(self, X, y) -> tuple[float, float]:
        probs = self.predict_proba(X)
        loss = -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))
        return float(loss), float(np.mean(probs.argmax(1) == y))

    def fit(self, X, y, X_val, y_val, epochs=80, lr=0.05, batch_size=32, l2=1e-4,
            momentum=0.9, augment=False, seed=0) -> dict[str, list[float]]:
        """Mini-batch gradient descent with momentum (optional random-shift augmentation)."""
        rng = np.random.default_rng(seed)
        vel = {k: np.zeros_like(v) for k, v in self.p.items()}
        hist: dict[str, list[float]] = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for s in range(0, len(X), batch_size):
                idx = order[s:s + batch_size]
                xb = X[idx]
                if augment:
                    xb = shift(xb.reshape(-1, IMG, IMG), int(rng.integers(-1, 2)),
                               int(rng.integers(-1, 2))).reshape(len(idx), -1)
                _, grads = self.loss_and_grads(xb, y[idx], l2)
                for k in self.p:
                    vel[k] = momentum * vel[k] - lr * grads[k]
                    self.p[k] += vel[k]
            for name, (a, b) in (("train", (X, y)), ("val", (X_val, y_val))):
                loss, acc = self.evaluate(a, b)
                hist[f"{name}_loss"].append(loss)
                hist[f"{name}_acc"].append(acc)
        return hist

    def save(self, path: Path) -> None:
        np.savez(path, **self.p)

    @classmethod
    def load(cls, path: Path) -> NeuralNetwork:
        with np.load(path) as f:
            return cls(params={k: f[k] for k in f.files})
