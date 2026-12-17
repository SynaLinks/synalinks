# License Apache 2.0
"""Zero-token baselines on the guide's data, carried to B by adding their weight change.

- random search: 10 Gaussian perturbations of A (the agent's evaluation budget); keep the
  best on the 48 training points if it beats A.
- fine-tune: full-batch gradient descent on the same 48 points (cross-entropy).

    python examples/weight_space_programming/baselines.py
"""

import json

import numpy as np

from examples.weight_space_programming.run import network_of
from examples.weight_space_programming.run import rule
from examples.weight_space_programming.run import scores
from examples.weight_space_programming.run import train


def arrays(network):
    return [np.array(v, dtype="float64") for v in network["weights"].values()]


def with_arrays(network, values):
    keys = list(network["weights"])
    return {**network, "weights": {k: v.tolist() for k, v in zip(keys, values)}}


def forward(params, X):
    W1, b1, W2, b2 = params
    H = np.maximum(0, X @ W1 + b1)
    return H, H @ W2 + b2


def accuracy(params, X, Y):
    return float(np.mean(np.argmax(forward(params, X)[1], 1) == Y))


def random_search(params, X, Y, budget, rng, sigma):
    best, best_acc = params, accuracy(params, X, Y)
    for _ in range(budget):
        cand = [p + rng.normal(0, sigma, p.shape) for p in params]
        if (acc := accuracy(cand, X, Y)) > best_acc:
            best, best_acc = cand, acc
    return best


def fine_tune(params, X, Y, steps=300, lr=0.5):
    W1, b1, W2, b2 = (p.copy() for p in params)
    for _ in range(steps):
        H, Z = forward((W1, b1, W2, b2), X)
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
            param -= lr * grad
    return [W1, b1, W2, b2]


def main():
    A, B = network_of(train(0)), network_of(train(1))
    pA, pB = arrays(A), arrays(B)
    results = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)  # same draws as run.py
        X = rng.uniform(-2, 2, (48, 2))
        rng.uniform(-2, 2, (48, 2))  # validation split, unused
        test = rng.uniform(-2, 2, (2000, 2))
        Y = rule(X)
        methods = {
            f"random search sigma={s}": random_search(pA, X, Y, 10, rng, s)
            for s in (0.1, 0.3, 1.0)
        }
        methods["fine-tune (48 points)"] = fine_tune(pA, X, Y)
        for name, pA2 in methods.items():
            delta = [a2 - a for a2, a in zip(pA2, pA)]
            results.append(
                {
                    "seed": seed,
                    "method": name,
                    "A": scores(with_arrays(A, pA2), A, test),
                    "B (+ delta)": scores(
                        with_arrays(B, [b + d for b, d in zip(pB, delta)]), B, test
                    ),
                }
            )
    for r in results:
        print(json.dumps(r))
    return results


if __name__ == "__main__":
    main()
