# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import os
import tempfile
import unittest
from typing import Literal

import numpy as np

from synalinks.src import testing
from synalinks.src.backend import DataModel
from synalinks.src.modules.core.input_module import Input
from synalinks.src.modules.neural_networks.neural_network import NeuralNetwork
from synalinks.src.modules.neural_networks.neural_network import disguise_network
from synalinks.src.modules.neural_networks.neural_network import load_network
from synalinks.src.modules.neural_networks.neural_network import network_from_model
from synalinks.src.modules.neural_networks.neural_network import validate_network
from synalinks.src.programs import Program
from synalinks.src.utils.keras_backend import import_keras

try:
    keras = import_keras()
except ImportError:  # the `neural` extra is optional
    keras = None


class Point(DataModel):
    x: float
    y: float


class Side(DataModel):
    side: Literal["left", "right"]


class Height(DataModel):
    height: float


def mlp(outputs=2):
    return keras.Sequential(
        [
            keras.Input((2,)),
            keras.layers.Dense(4, activation="relu"),
            keras.layers.Dense(outputs),
        ]
    )


@unittest.skipIf(keras is None, "requires the `neural` extra (keras, jax)")
class NeuralNetworkTest(testing.TestCase):
    async def test_classification_and_regression_outputs(self):
        inputs = Input(data_model=Point)
        side = await NeuralNetwork(model=mlp(2), data_model=Side)(inputs)
        height = await NeuralNetwork(model=mlp(1), data_model=Height)(inputs)
        self.assertIn(
            (await Program(inputs, side)(Point(x=1, y=2))).get("side"), ("left", "right")
        )
        self.assertIsInstance(
            (await Program(inputs, height)(Point(x=1, y=2))).get("height"), float
        )

    async def test_save_and_load_keep_the_network(self):
        inputs = Input(data_model=Point)
        program = Program(
            inputs, await NeuralNetwork(model=mlp(), data_model=Side)(inputs)
        )
        path = os.path.join(tempfile.mkdtemp(), "program.json")
        program.save(path)
        loaded = Program.load(path)
        before, after = program.trainable_variables[0], loaded.trainable_variables[0]
        self.assertEqual(before.get("architecture"), after.get("architecture"))
        self.assertEqual(before.get("weights"), after.get("weights"))
        point = Point(x=0.3, y=-1.2)
        self.assertEqual(
            (await program(point)).get_json(), (await loaded(point)).get_json()
        )

    def test_validation_rejects_bad_networks(self):
        network = network_from_model(mlp())
        self.assertIsNone(validate_network(network, 2, 2))
        self.assertIn("max_params", validate_network(network, 2, 2, max_params=5))
        self.assertIn("expected (1, 3)", validate_network(network, 2, 3))
        wrong_shape = {**network, "weights": {**network["weights"]}}
        path = next(iter(wrong_shape["weights"]))
        wrong_shape["weights"][path] = [[0.0]]
        self.assertIn("shape", validate_network(wrong_shape, 2, 2))
        unknown = {**network, "weights": {**network["weights"], "nowhere/kernel": [0.0]}}
        self.assertIn("match no variable", validate_network(unknown, 2, 2))

    def test_safe_mode_refuses_lambda(self):
        model = keras.Sequential(
            [keras.Input((2,)), keras.layers.Lambda(lambda x: x * 2)]
        )
        self.assertIn("Lambda", validate_network(network_from_model(model), 2, 2))

    def test_disguise_keeps_the_function_and_changes_the_weights(self):
        network = network_from_model(mlp())
        twin = disguise_network(network, seed=1)
        x = np.random.default_rng(0).normal(size=(64, 2)).astype("float32")
        np.testing.assert_allclose(
            np.asarray(load_network(network)(x)),
            np.asarray(load_network(twin)(x)),
            atol=1e-5,
        )
        self.assertNotEqual(network["weights"], twin["weights"])
