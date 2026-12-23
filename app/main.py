"""FastAPI service: serves the model and the web UI."""
from __future__ import annotations

import json
import random
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import train
from .network import NeuralNetwork, center, load_digits, split


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (train.ART / "model.npz").exists():
        train.run()  # first start: train automatically
    app.state.model = NeuralNetwork.load(train.ART / "model.npz")
    app.state.metrics = json.loads((train.ART / "metrics.json").read_text())
    X, y = load_digits(train.DATA)
    app.state.test = split(X, y)[4:]
    yield


app = FastAPI(title="Digit Recognizer", lifespan=lifespan)


class PredictRequest(BaseModel):
    pixels: list[Annotated[float, Field(ge=0, le=16)]] = Field(min_length=64, max_length=64)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def predict(req: PredictRequest):
    img = center(np.array(req.pixels).reshape(8, 8) / 16.0)
    probs = app.state.model.predict_proba(img.reshape(1, -1))[0]
    return {"digit": int(probs.argmax()), "probabilities": probs.tolist()}


@app.get("/api/sample")
def sample():
    X, y = app.state.test
    i = random.randrange(len(y))
    return {"pixels": (X[i] * 16).tolist(), "label": int(y[i])}


@app.get("/api/metrics")
def metrics():
    return app.state.metrics


app.mount("/", StaticFiles(directory=train.ROOT / "app" / "static", html=True), name="static")
