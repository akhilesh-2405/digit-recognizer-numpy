"""Train the network and write the model, metrics and plots to artifacts/.

Run:  python -m app.train
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .network import NeuralNetwork, load_digits, split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "digits.csv.gz"
ART = ROOT / "artifacts"


def run(epochs: int = 80, hidden: int = 64, seed: int = 0) -> dict:
    X, y = load_digits(DATA)
    Xtr, ytr, Xva, yva, Xte, yte = split(X, y, seed)
    net = NeuralNetwork(hidden, seed)
    hist = net.fit(Xtr, ytr, Xva, yva, epochs=epochs, seed=seed)
    test_loss, test_acc = net.evaluate(Xte, yte)
    pred = net.predict_proba(Xte).argmax(1)
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (yte, pred), 1)

    ART.mkdir(exist_ok=True)
    net.save(ART / "model.npz")
    metrics = {"history": hist, "test_accuracy": test_acc, "test_loss": test_loss,
               "confusion": cm.tolist(), "hidden": hidden, "epochs": epochs,
               "samples": {"train": len(ytr), "val": len(yva), "test": len(yte)}}
    (ART / "metrics.json").write_text(json.dumps(metrics))
    _plots(hist, cm, Xte, yte, pred)
    print(f"Test accuracy: {test_acc:.2%}  |  test loss: {test_loss:.3f}")
    return metrics


def _plots(hist, cm, X, y, pred) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("loss", "acc")):
        ax.plot(hist[f"train_{name}"], label="train")
        ax.plot(hist[f"val_{name}"], label="validation")
        ax.set(title=name, xlabel="epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(ART / "training_curves.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    for i, j in np.ndindex(10, 10):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xlabel="predicted", ylabel="true", title="Confusion matrix (test set)",
           xticks=range(10), yticks=range(10))
    fig.tight_layout()
    fig.savefig(ART / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(9, 4.2))
    for ax, img, t, p in zip(axes.flat, X, y, pred):
        ax.imshow(img.reshape(8, 8), cmap="gray_r")
        ax.set_title(f"true {t} / pred {p}", color="green" if t == p else "red", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ART / "predictions.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    run()
