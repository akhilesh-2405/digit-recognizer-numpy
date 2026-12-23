<h1 align="center">🧠 Digit Recognizer</h1>
<p align="center"><b>A neural network built from scratch with NumPy only. No TensorFlow, no PyTorch, no scikit-learn.</b><br>Draw a digit in your browser and watch the network think in real time.</p>
<p align="center">![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![License](https://img.shields.io/badge/license-MIT-green) <img src="https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white"> [![CI](https://github.com/akhilesh-2405/digit-recognizer-numpy/actions/workflows/ci.yml/badge.svg)](https://github.com/akhilesh-2405/digit-recognizer-numpy/actions)</p>

<!-- Add a screenshot or GIF of the app: save it as docs/demo.png, then uncomment the line below -->
<!-- <p align="center"><img src="docs/demo.png" width="800" alt="Demo"></p> -->

## ✨ Features

- 🎨 **Live drawing pad** with instant prediction and per-digit probability bars
- 🔍 **See what the model sees**: the 8×8 image fed to the network
- 📈 **Training dashboard**: loss/accuracy curves and a confusion matrix
- 🧮 **Everything hand-written**: forward pass, backpropagation, momentum SGD, L2 regularisation
- ✅ **Gradient-checked**: unit tests compare backprop against numerical derivatives

## 📊 Results

| Metric        | Value                                             |
| ------------- | ------------------------------------------------- |
| Test accuracy | **~97%** on 15% held-out data (270 unseen images) |
| Architecture  | 64 → 64 (ReLU) → 10 (softmax)                     |
| Split         | 70% train / 15% validation / 15% test             |
| Optimiser     | Mini-batch SGD + momentum, cross-entropy + L2     |

<p align="center"><img src="docs/training_curves.png" width="48%"> <img src="docs/confusion_matrix.png" width="34%"></p>

## 🏗️ How it works

```mermaid
flowchart LR
  A[Canvas drawing] --> B[Downsample to 8×8] --> C[Centre by mass] --> D["Hidden layer<br/>64 ReLU neurons"] --> E["Softmax<br/>10 probabilities"]
```

**Forward pass:** `h = ReLU(xW₁ + b₁)`, then `p = softmax(hW₂ + b₂)`.
**Backward pass:** the output error `p − y` flows backwards through the layers to give each weight's gradient, which gradient descent uses to update the weights.

## 🚀 Quick start

```bash
git clone https://github.com/YOUR_USERNAME/REPO.git && cd REPO
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000**. Interactive API docs are at `/docs`.
Retrain the model with `python -m app.train`, which also regenerates the plots in `artifacts/`.

## 🔌 API

| Method | Endpoint       | Description                                                |
| ------ | -------------- | ---------------------------------------------------------- |
| POST   | `/api/predict` | 64 pixel values (0–16) → predicted digit and probabilities |
| GET    | `/api/sample`  | A random unseen test image with its true label             |
| GET    | `/api/metrics` | Training history, test accuracy, confusion matrix          |

## 🗂️ Structure

```
app/network.py   # the neural network (NumPy only)
app/train.py     # training script + matplotlib plots
app/main.py      # FastAPI service
app/static/      # custom HTML/CSS/JS front end
tests/           # gradient check, learning test, API tests
```

## 🧪 Tests

`pip install pytest httpx` then `python -m pytest`

## ⚠️ Limitations and next steps

- Uses the small 8×8 UCI digits dataset, so unusual handwriting can be misread.
- Ideas: train on 28×28 MNIST, add a second hidden layer, add dropout, deploy online.

## 📄 Licence and data

MIT. Data: [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80) (CC BY 4.0).
