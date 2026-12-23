import numpy as np

from app.network import NeuralNetwork, center, load_digits, shift, softmax, split
from app.train import DATA


def test_softmax_rows_sum_to_one():
    p = softmax(np.random.default_rng(0).normal(size=(5, 10)) * 50)
    assert np.allclose(p.sum(axis=1), 1) and np.isfinite(p).all()


def test_backprop_matches_numerical_gradient():
    """The gold-standard test: analytic gradients == finite differences."""
    rng = np.random.default_rng(1)
    net, X, y = NeuralNetwork(hidden=5), rng.random((6, 64)), rng.integers(0, 10, 6)
    _, grads = net.loss_and_grads(X, y)
    for name in ("W1", "b1", "W2", "b2"):
        flat = net.p[name].reshape(-1)
        for i in rng.choice(flat.size, 3, replace=False):
            old, eps = flat[i], 1e-6
            flat[i] = old + eps
            up = net.loss_and_grads(X, y)[0]
            flat[i] = old - eps
            down = net.loss_and_grads(X, y)[0]
            flat[i] = old
            assert np.isclose((up - down) / (2 * eps), grads[name].reshape(-1)[i], atol=1e-5)


def test_shift_and_center():
    img = np.zeros((1, 8, 8))
    img[0, 0, 0] = 1
    assert shift(img, 1, 1)[0, 1, 1] == 1
    c = center(img[0])
    assert c.sum() == 1 and abs(np.argwhere(c)[0] - 3.5).max() <= 1


def test_training_learns():
    X, y = load_digits(DATA)
    Xtr, ytr, Xva, yva, _, _ = split(X, y)
    net = NeuralNetwork(hidden=16)
    hist = net.fit(Xtr, ytr, Xva, yva, epochs=25)
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert hist["val_acc"][-1] > 0.9
