# License Apache 2.0
"""Add a rule to a trained network with `RLMOptimizer`, then replay the patch on another.

Two networks are trained by backprop (plain NumPy) to label points "right" when x > 0.
The new rule: points with y > 1 are "right" too. The agent edits network A inside
`program.fit()`; the patch program it submits is then replayed, without the agent, on
network B, trained from another seed. Scores on 2,000 fresh points:
  - band: accuracy on y > 1, where the rule applies;
  - kept: share of points with y <= 1 whose label did not change.

    python examples/weight_space_programming/run.py --model codex/default --effort medium
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Literal

import numpy as np

import synalinks

os.environ.setdefault("KERAS_BACKEND", "numpy")  # its NumPy backend needs jax
import keras  # noqa: E402


class Point(synalinks.DataModel):
    x: float
    y: float


class Side(synalinks.DataModel):
    side: Literal["left", "right"]


def rule(points):
    """The new behaviour: right when x > 0 (the trained rule) or y > 1 (the new one)."""
    return np.where((points[:, 0] > 0) | (points[:, 1] > 1), 1, 0)


def train(seed, steps=500):
    """A 2-8-2 ReLU network trained by plain gradient descent on the old rule only."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (512, 2))
    Y = (X[:, 0] > 0).astype(int)
    W1, b1 = rng.normal(0, 1, (2, 8)), np.zeros(8)
    W2, b2 = rng.normal(0, 1, (8, 2)), np.zeros(2)
    for _ in range(steps):
        H = np.maximum(0, X @ W1 + b1)
        Z = H @ W2 + b2
        P = np.exp(Z - Z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        P[np.arange(len(Y)), Y] -= 1
        G = P / len(Y)
        GH = (G @ W2.T) * (H > 0)
        for param, grad in (
            (W1, X.T @ GH),
            (b1, GH.sum(0)),
            (W2, H.T @ G),
            (b2, G.sum(0)),
        ):
            param -= 0.5 * grad
    model = keras.Sequential(
        [
            keras.Input((2,)),
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(2),
        ]
    )
    model.set_weights([W1, b1, W2, b2])
    return model


def network_of(model):
    """A model as `KerasNetwork` JSON, the form the optimizer and its patches see."""
    return synalinks.NeuralNetwork(
        model=model,
        data_model=Side,
        description_of_io="inputs: the x and y of a point; outputs: logits of left, right",
    ).network


def labels(network, points):
    module = synalinks.NeuralNetwork(network=network, data_model=Side)
    return np.argmax(np.asarray(module.keras_model()(points.astype("float32"))), axis=1)


def scores(patched, base, points):
    band = points[:, 1] > 1
    now, before = labels(patched, points), labels(base, points)
    return {
        "band": round(float(np.mean(now[band] == rule(points)[band])), 3),
        "kept": round(float(np.mean(now[~band] == before[~band])), 3),
    }


def dataset(points):
    x = np.array([Point(x=float(a), y=float(b)) for a, b in points], dtype="object")
    y = np.array([Side(side=["left", "right"][k]) for k in rule(points)], dtype="object")
    return x, y


async def main(model, budget, iterations, seed, out, effort=None):
    A, B = network_of(train(0)), network_of(train(1))
    inputs = synalinks.Input(data_model=Point)
    outputs = await synalinks.NeuralNetwork(network=A, data_model=Side)(inputs)
    program = synalinks.Program(
        inputs=inputs, outputs=outputs, description="Labels a point left or right"
    )
    optimizer = synalinks.RLMOptimizer(
        language_model=synalinks.language_models.get(
            model
        ),  # `codex/...`: a subscription
        max_evaluations=budget,
        max_iterations=iterations,
        reasoning_effort=effort,
    )
    program.compile(reward=synalinks.rewards.ExactMatch(), optimizer=optimizer)
    rng = np.random.default_rng(seed)
    train_x, train_y = dataset(rng.uniform(-2, 2, (48, 2)))
    val = dataset(rng.uniform(-2, 2, (48, 2)))
    test = rng.uniform(-2, 2, (2000, 2))
    await program.fit(
        x=train_x, y=train_y, validation_data=val, epochs=1, batch_size=48, verbose=0
    )
    variable = program.trainable_variables[0]
    A2 = {k: variable.get(k) for k in ("architecture", "weights", "description")}
    report = optimizer.reports[0]
    result = {
        "model": model,
        "budget": budget,
        "seed": seed,
        "session": {k: v for k, v in report.items() if k != "patch"},
        "A before": scores(A, A, test),
        "A after fit": scores(A2, A, test),
    }
    if report.get("patch"):  # replay the program on B, which the agent never saw
        B2, error = await optimizer.replay(report["patch"], B)
        result["B replay"] = scores(B2, B, test) if B2 else {"error": error}
        result["B before"] = scores(B, B, test)
    print(json.dumps(result, indent=1))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(
            json.dumps({**result, "patch": report.get("patch")}, indent=1)
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--effort")
    ap.add_argument("--out")
    a = ap.parse_args()
    asyncio.run(main(a.model, a.budget, a.iterations, a.seed, a.out, a.effort))
