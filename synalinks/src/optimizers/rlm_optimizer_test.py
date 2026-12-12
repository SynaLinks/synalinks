# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import json
import unittest
from typing import Literal
from unittest.mock import patch

import numpy as np

from synalinks.src import testing
from synalinks.src.backend import DataModel
from synalinks.src.modules.core.input_module import Input
from synalinks.src.modules.language_models import LanguageModel
from synalinks.src.modules.neural_networks.neural_network import NeuralNetwork
from synalinks.src.optimizers.rlm_optimizer import RLMOptimizer
from synalinks.src.optimizers.rlm_optimizer import _same
from synalinks.src.programs import Program
from synalinks.src.rewards.exact_match import ExactMatch
from synalinks.src.utils.keras_backend import import_keras

try:
    keras = import_keras()
except ImportError:  # the `neural` extra is optional
    keras = None


class Number(DataModel):
    x: float


class Sign(DataModel):
    sign: Literal["positive", "negative"]


# Swaps the two output units: generic, so it holds on any reparametrization.
GOOD = """
def patch(network):
    weights = dict(network["weights"])
    kernel = [p for p in weights if p.endswith("/kernel")][-1]
    bias = [p for p in weights if p.endswith("/bias")][-1]
    weights[kernel] = [row[::-1] for row in weights[kernel]]
    weights[bias] = weights[bias][::-1]
    return {**network, "weights": weights}
"""

# Boosts hidden unit 0 by index: it helps on this copy, not on a permuted one.
LEAKY = """
def patch(network):
    weights = dict(network["weights"])
    kernel = [p for p in weights if p.endswith("/kernel")][-1]
    weights[kernel] = [[100.0, 0.0]] + weights[kernel][1:]
    return {**network, "weights": weights}
"""

BROKEN = "def patch(network):\n    return {'architecture': {}, 'weights': {}}\n"


def inverted_network():
    """relu units of x, -x, 2x, -2x, wired to the wrong labels: every sign is wrong."""
    model = keras.Sequential(
        [
            keras.Input((1,)),
            keras.layers.Dense(4, activation="relu"),
            keras.layers.Dense(2),
        ]
    )
    model.layers[0].kernel.assign(np.array([[1.0, -1.0, 2.0, -2.0]]))
    model.layers[0].bias.assign(np.zeros(4))
    model.layers[1].kernel.assign(
        np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    )
    model.layers[1].bias.assign(np.zeros(2))
    return model


def agent_turn(code):
    """A litellm response where the agent runs `code` in its sandbox."""
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "run_python_code", "arguments": json.dumps({"code": code})},
    }
    return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}


async def fit(code, **optimizer_kwargs):
    inputs = Input(data_model=Number)
    outputs = await NeuralNetwork(model=inverted_network(), data_model=Sign)(inputs)
    program = Program(inputs=inputs, outputs=outputs)
    optimizer = RLMOptimizer(
        language_model=LanguageModel(model="ollama/mistral"), **optimizer_kwargs
    )
    program.compile(reward=ExactMatch(), optimizer=optimizer)
    xs = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]
    x = np.array([Number(x=v) for v in xs], dtype="object")
    y = np.array(
        [Sign(sign="positive" if v > 0 else "negative") for v in xs], dtype="object"
    )
    with patch("litellm.acompletion", side_effect=[agent_turn(code)]):
        await program.fit(
            x=x, y=y, epochs=1, batch_size=len(xs), verbose=0, validation_data=(x, y)
        )
    return program, optimizer, x


@unittest.skipIf(keras is None, "requires the `neural` extra (keras, jax)")
class RLMOptimizerTest(testing.TestCase):
    async def test_accepts_a_generic_patch_and_free_invalid_evaluations(self):
        code = (
            f"print(evaluate(patch={BROKEN!r}))\n"
            f"print(evaluate(patch={GOOD!r}))\n"
            f"submit(result={{'patch': {GOOD!r}}})"
        )
        program, optimizer, x = await fit(code, max_evaluations=5)
        report = optimizer.reports[0]
        self.assertTrue(report["accepted"], report.get("reason"))
        self.assertEqual(report["evaluations_used"], 1)  # the broken patch cost nothing
        self.assertEqual(report["transfer"], "passed")
        predictions = await program.predict(x, verbose=0)
        self.assertEqual(
            [p.get("sign") for p in predictions], ["negative"] * 3 + ["positive"] * 3
        )

    async def test_budget_is_enforced_on_the_host(self):
        code = (
            "\n".join([f"print(evaluate(patch={GOOD!r}))"] * 3)
            + f"\nsubmit(result={{'patch': {GOOD!r}}})"
        )
        _, optimizer, _ = await fit(code, max_evaluations=2)
        self.assertEqual(optimizer.reports[0]["evaluations_used"], 2)

    async def test_transfer_gate_rejects_an_internals_dependent_patch(self):
        program, optimizer, x = await fit(f"submit(result={{'patch': {LEAKY!r}}})")
        report = optimizer.reports[0]
        self.assertFalse(report["accepted"])
        self.assertIn("transfer", report["reason"])
        # Rejected: the network is the original one, which still gets every sign wrong.
        predictions = await program.predict(x, verbose=0)
        self.assertEqual(
            [p.get("sign") for p in predictions], ["positive"] * 3 + ["negative"] * 3
        )

    async def test_without_the_transfer_gate_the_leaky_patch_gets_in(self):
        _, optimizer, _ = await fit(
            f"submit(result={{'patch': {LEAKY!r}}})", symmetry_checks=0
        )
        self.assertTrue(optimizer.reports[0]["accepted"])

    async def test_build_requires_a_neural_network(self):
        with self.assertRaisesRegex(ValueError, "NeuralNetwork"):
            await RLMOptimizer(
                language_model=LanguageModel(model="ollama/mistral")
            ).build([])

    def test_round_off_is_relative_to_the_largest_output(self):
        # large logits carry float32 round-off well above 1e-6 on the small ones
        self.assertTrue(_same({"a": 71.0, "b": 1e-5}, {"a": 71.00003, "b": -2e-5}))
        self.assertFalse(_same({"a": 71.0, "b": 0.0}, {"a": 71.0, "b": 0.1}))
        self.assertFalse(_same({"a": 1e-3}, {"a": 2e-3}))

    def test_config_round_trip(self):
        optimizer = RLMOptimizer(
            language_model=LanguageModel(model="ollama/mistral"),
            max_evaluations=7,
            symmetry_checks=3,
        )
        restored = RLMOptimizer.from_config(optimizer.get_config())
        self.assertEqual(restored.max_evaluations, 7)
        self.assertEqual(restored.symmetry_checks, 3)
        self.assertIs(restored.sandbox_type, optimizer.sandbox_type)
