# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import hashlib
import json
from typing import Any
from typing import Dict
from typing import List

import numpy as np

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import Field
from synalinks.src.backend import JsonDataModel
from synalinks.src.backend import SymbolicDataModel
from synalinks.src.backend import Trainable
from synalinks.src.backend.common.op_scope import SAMPLE_INDEX
from synalinks.src.modules.module import Module
from synalinks.src.utils.keras_backend import import_keras


class KerasNetwork(Trainable):
    """A Keras network as JSON: its architecture and its weights, keyed by path.

    Weights are keyed by Keras variable path (e.g. ``"sequential/dense/kernel"``)
    rather than by position, so inserting a layer only changes the new layer's
    entries. A path missing from ``weights`` keeps its initializer; a path that
    matches no variable of the architecture is an error.
    """

    architecture: Dict[str, Any] = Field(
        description="The Keras model, as `keras.saving.serialize_keras_object(model)`",
    )
    weights: Dict[str, List[Any]] = Field(
        description="The weights by variable path, e.g. 'sequential/dense/kernel', "
        "as nested lists",
    )
    description: str = Field(
        description="What the network's inputs and outputs mean",
        default="",
    )


def network_from_model(model, description=""):
    """The `KerasNetwork` JSON of a built Keras model."""
    keras = import_keras()
    return {
        # Through JSON, so tuples become lists: the same value the variable holds.
        "architecture": json.loads(
            json.dumps(keras.saving.serialize_keras_object(model))
        ),
        "weights": {w.path: np.asarray(w.numpy()).tolist() for w in model.weights},
        "description": description,
    }


def load_architecture(network):
    """Rebuild the model in Keras safe mode (no `Lambda` or other serialized code)."""
    keras = import_keras()
    model = keras.saving.deserialize_keras_object(network["architecture"], safe_mode=True)
    if not model.built:
        raise ValueError("The architecture must declare its input shape (`keras.Input`).")
    return model


def load_weights(model, weights):
    """Assign weights by path; unknown paths and wrong shapes are errors."""
    by_path = {w.path: w for w in model.weights}
    unknown = sorted(set(weights) - set(by_path))
    if unknown:
        raise ValueError(
            f"These weights match no variable of the architecture: {unknown}"
        )
    for path, value in weights.items():
        variable = by_path[path]
        value = np.asarray(value, dtype=variable.dtype)
        if value.shape != tuple(variable.shape):
            raise ValueError(
                f"Weight '{path}' has shape {value.shape}, "
                f"expected {tuple(variable.shape)}"
            )
        variable.assign(value)
    return model


def load_network(network):
    return load_weights(load_architecture(network), network["weights"])


def validate_network(network, n_inputs, n_outputs, max_params=None):
    """Why a candidate network cannot be used, or None if it can.

    Rebuilds it in safe mode, checks every weight path and shape, the parameter count,
    and runs one forward pass, which also catches layers the backend cannot run.
    """
    try:
        model = load_network(network)
        if max_params is not None and model.count_params() > max_params:
            return f"{model.count_params()} parameters, more than max_params={max_params}"
        out = np.asarray(model(np.zeros((1, n_inputs), dtype="float32")))
    except Exception as e:  # any failure is a reason to reject the candidate
        return f"{type(e).__name__}: {e}"
    if out.shape != (1, n_outputs):
        return f"output shape {out.shape}, expected (1, {n_outputs})"
    if not np.all(np.isfinite(out)):
        return "the forward pass returned non-finite values"
    return None


def disguise_network(network, seed):
    """The same function with different internals.

    For each `Dense` followed by a `Dense` in a `Sequential` model, permutes the first
    layer's units, and rescales them by positive factors when its activation is
    positively homogeneous (relu, linear). A patch that is correct for the network
    is correct for its disguise; one that relies on unit indices or magnitudes is not.
    Raises ValueError for architectures it cannot disguise.
    """
    keras = import_keras()
    model = load_network(network)
    if not isinstance(model, keras.Sequential):
        raise ValueError("Only `Sequential` networks can be disguised.")
    rng = np.random.default_rng(seed)
    dense = keras.layers.Dense
    changed = False
    for a, b in zip(model.layers, model.layers[1:]):
        if not (isinstance(a, dense) and isinstance(b, dense)):
            continue
        units = a.units
        perm = rng.permutation(units)
        homogeneous = getattr(a.activation, "__name__", "") in ("relu", "linear")
        scale = rng.uniform(0.5, 2.0, units) if homogeneous else np.ones(units)
        a.kernel.assign((np.asarray(a.kernel) * scale)[:, perm])
        if a.use_bias:
            a.bias.assign((np.asarray(a.bias) * scale)[perm])
        b.kernel.assign((np.asarray(b.kernel) / scale[:, None])[perm])
        changed = True
    if not changed:
        raise ValueError("The network has no Dense -> Dense pair to disguise.")
    return {**network_from_model(model), "description": network.get("description", "")}


def _resolve(schema, prop):
    ref = prop.get("$ref")
    return schema.get("$defs", {}).get(ref.split("/")[-1], prop) if ref else prop


def input_features(json_inputs, schema):
    """The numeric fields of the inputs, in schema order, as a float vector.

    Numbers and booleans give one feature, lists of numbers one per item; other
    fields are not read by the network.
    """
    features = []
    for key, prop in schema.get("properties", {}).items():
        value = json_inputs.get(key)
        if isinstance(value, (bool, int, float)):
            features.append(float(value))
        elif isinstance(value, list) and all(
            isinstance(v, (bool, int, float)) for v in value
        ):
            features.extend(float(v) for v in value)
    return np.asarray(features, dtype="float32")


def output_decoder(schema):
    """`(n_outputs, decode)` for the output schema.

    One enum field: one output unit per label, decoded by argmax (classification).
    Only number fields: one output unit per field (regression).
    """
    props = schema.get("properties", {})
    resolved = {k: _resolve(schema, p) for k, p in props.items()}
    if len(resolved) == 1:
        ((key, prop),) = resolved.items()
        if "enum" in prop:
            labels = prop["enum"]
            return len(labels), lambda y: {key: labels[int(np.argmax(y))]}
    if resolved and all(
        p.get("type") in ("number", "integer") for p in resolved.values()
    ):
        keys = list(resolved)
        integer = {k for k, p in resolved.items() if p.get("type") == "integer"}
        return len(keys), lambda y: {
            k: int(round(float(v))) if k in integer else float(v) for k, v in zip(keys, y)
        }
    raise ValueError(
        "`NeuralNetwork` outputs one enum field (classification) or only number "
        f"fields (regression), got: {list(props)}"
    )


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@synalinks_export(
    [
        "synalinks.modules.NeuralNetwork",
        "synalinks.NeuralNetwork",
    ]
)
class NeuralNetwork(Module):
    """A small Keras network whose architecture and weights are a trainable variable.

    The network runs for inference only, on Keras' NumPy backend by default (which
    needs `keras` and `jax`: `pip install synalinks[neural]`). No gradients are used:
    an optimizer such as `RLMOptimizer` edits the `KerasNetwork` variable directly.

    The numeric fields of the input, in schema order, form the feature vector. The
    output `data_model` holds either one enum field (classification, one output unit
    per label) or only number fields (regression, one output unit per field).

    Example:

    ```python
    import keras
    import synalinks
    from typing import Literal

    class Point(synalinks.DataModel):
        x: float
        y: float

    class Side(synalinks.DataModel):
        side: Literal["inside", "outside"]

    model = keras.Sequential(
        [keras.Input((2,)), keras.layers.Dense(8, activation="relu"),
         keras.layers.Dense(2)]
    )
    inputs = synalinks.Input(data_model=Point)
    outputs = await synalinks.NeuralNetwork(model=model, data_model=Side)(inputs)
    program = synalinks.Program(inputs=inputs, outputs=outputs)
    ```

    Args:
        model (keras.Model): Optional. A built Keras model, converted into the variable.
        network (dict): Optional. A `KerasNetwork` JSON, used when `model` is not given.
        schema (dict): Optional. The output JSON schema.
        data_model (DataModel): Optional. The output data model.
        description_of_io (str): Optional. What the inputs and outputs mean, for the
            optimizer.
        max_params (int): The largest parameter count a network may have (default 10_000).
        name (str): Optional. The name of the module.
        description (str): Optional. The description of the module.
        trainable (bool): Whether the network can be edited by an optimizer.
    """

    def __init__(
        self,
        model=None,
        network=None,
        schema=None,
        data_model=None,
        description_of_io="",
        max_params=10_000,
        name=None,
        description=None,
        trainable=True,
    ):
        super().__init__(name=name, description=description, trainable=trainable)
        if not schema and data_model:
            schema = data_model.get_schema()
        if not schema:
            raise ValueError("You should provide either `schema` or `data_model`.")
        if model is None and network is None:
            raise ValueError("You should provide either `model` or `network`.")
        self.schema = schema
        self.n_outputs, self.decode = output_decoder(schema)
        self.max_params = max_params
        if network is None:
            network = network_from_model(model, description=description_of_io)
        self.network = network
        error = validate_network(
            network,
            load_architecture(network).input_shape[-1],
            self.n_outputs,
            max_params,
        )
        if error:
            raise ValueError(f"Invalid network: {error}")
        self.state = self.add_variable(
            initializer=KerasNetwork(**network).get_json(),
            data_model=KerasNetwork,
            name="state_" + self.name,
        )
        self._model, self._keys = None, (None, None)

    def keras_model(self):
        """The Keras model of the current variable, rebuilt only when it changed."""
        architecture, weights = self.state.get("architecture"), self.state.get("weights")
        arch_key, weights_key = _digest(architecture), _digest(weights)
        if arch_key != self._keys[0]:
            self._model = load_architecture({"architecture": architecture})
            self._keys = (arch_key, None)
        if weights_key != self._keys[1]:
            load_weights(self._model, weights)
            self._keys = (arch_key, weights_key)
        return self._model

    async def call(self, inputs, training=False):
        if not inputs:
            return None
        x = input_features(inputs.get_json(), inputs.get_schema())
        y = np.asarray(self.keras_model()(x[None, :]))[0]
        result = self.decode(y)
        if training:
            self.state.get("current_predictions").append(
                {
                    "inputs": inputs.get_json(),
                    "outputs": result,
                    "reward": None,
                    "sample": SAMPLE_INDEX.get(),
                }
            )
        return JsonDataModel(json=result, schema=self.schema, name=self.name)

    async def compute_output_spec(self, inputs, training=False):
        return SymbolicDataModel(schema=self.schema, name=self.name)

    def get_config(self):
        return {
            "network": self.network,
            "schema": self.schema,
            "max_params": self.max_params,
            "name": self.name,
            "description": self.description,
            "trainable": self.trainable,
        }
