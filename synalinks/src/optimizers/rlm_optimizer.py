# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import asyncio
import contextvars
import hashlib
import json
import math
import textwrap

import numpy as np

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import DataModel
from synalinks.src.backend import Field
from synalinks.src.backend import JsonDataModel
from synalinks.src.modules.agents.rlm_agent import RecursiveLanguageModelAgent
from synalinks.src.modules.core.input_module import Input
from synalinks.src.modules.core.tool import Tool
from synalinks.src.modules.module import _CALL_CONTEXT
from synalinks.src.modules.neural_networks.neural_network import KerasNetwork
from synalinks.src.modules.neural_networks.neural_network import NeuralNetwork
from synalinks.src.modules.neural_networks.neural_network import disguise_network
from synalinks.src.modules.neural_networks.neural_network import load_architecture
from synalinks.src.modules.neural_networks.neural_network import validate_network
from synalinks.src.modules.synthesis.python_synthesis import _run_script
from synalinks.src.optimizers.evolutionary_optimizer import EvolutionaryOptimizer
from synalinks.src.optimizers.omega import MutationInputs
from synalinks.src.sandboxes.mirage_sandbox import MirageSandbox
from synalinks.src.saving.object_registration import get_registered_name
from synalinks.src.saving.object_registration import get_registered_object

NETWORK_FIELDS = ("architecture", "weights", "description")


class WeightPatch(DataModel):
    patch: str = Field(
        description=(
            "Python source defining `def patch(network: dict) -> dict`, a "
            "self-contained function (imports inside it) that returns the edited "
            "network: a dict with `architecture`, `weights` and `description`."
        ),
    )


def get_default_instructions():
    """Instructions for the agent that edits a `NeuralNetwork` in weight space."""
    return textwrap.dedent(
        """
        You edit a neural network's weights and architecture directly, without gradients.
        `inputs["current_variable"]` is the network: `architecture` (a Keras model
        serialized by `keras.saving.serialize_keras_object`), `weights` (variable path ->
        nested lists) and `description`. `inputs["bad_predictions"]` and
        `inputs["good_predictions"]` hold the program's worst and best predictions on
        the training batch, with their rewards. NumPy is available for inspecting tensors.
        To use Keras, set `os.environ["KERAS_BACKEND"] = "numpy"` before importing it.
        Include this setup inside `patch` if it imports Keras, because each replay starts
        in a fresh sandbox. Rebuild with `keras.saving.deserialize_keras_object` to run
        the model and probe its activations.

        Your deliverable is a program: the source of a self-contained
        `def patch(network) -> network` that edits the network it receives and returns
        it. Submit it with `submit(result={"patch": source})`.

        The patch is accepted only if all of these hold:
        - the network it returns rebuilds in Keras safe mode (no `Lambda`), every weight
          path matches a variable of the right shape, and inputs and outputs keep their
          sizes;
        - every training sample the current network handles best keeps its reward;
        - it predicts the same when replayed on reparametrized copies of the network
          (hidden units permuted and positively rescaled). Compute what you need from
          the `network` argument; never hard-code unit indices or weight values read
          from this copy.
        To grow the network, add units or layers whose initial effect is zero, so that
        what already works keeps working.
        """
    ).strip()


def _as_json(value):
    return value.get_json() if hasattr(value, "get_json") else value


def _floats(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [f for v in value for f in _floats(v)]
    return [abs(value)] if isinstance(value, float) else []


def _same(a, b, tolerance=None):
    """Equal predictions, up to reparametrization round-off.

    Float32 round-off grows with the largest output of the network, not with each
    output, so floats may differ by 1e-4 of the largest float in the prediction.
    """
    if tolerance is None:
        tolerance = 1e-4 * max(_floats(a) + _floats(b) + [0.01])
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(u, v, tolerance) for u, v in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= tolerance
    return a == b


@synalinks_export(
    [
        "synalinks.optimizers.RLMOptimizer",
        "synalinks.RLMOptimizer",
    ]
)
class RLMOptimizer(EvolutionaryOptimizer):
    """Edit `NeuralNetwork` variables with a Recursive Language Model agent.

    Each proposal is one `RecursiveLanguageModelAgent` session. The agent reads the
    network in a sandbox, may score patches on the training batch with a budget of
    `evaluate` calls, and submits a *patch program*: the source of
    `def patch(network) -> network`. The program, not a weights blob, is the
    deliverable: the optimizer replays it in a fresh sandbox and accepts the result
    only if it passes three gates:

    1. **Valid**: it rebuilds in Keras safe mode, weight paths and shapes match, the
       input and output sizes are kept and it is within the module's `max_params`.
    2. **Retention**: training samples at the parent's best reward keep their reward.
    3. **Transfer**: replayed on `symmetry_checks` reparametrized copies of the parent
       (hidden units permuted and positively rescaled, the same function with other
       internals), it predicts the same. This rejects patches that rely on one
       checkpoint's unit indices or weight magnitudes, which a reward on the training
       batch cannot see. Networks without a `Dense -> Dense` pair are reported as
       unchecked in `reports`.

    Accepted children then compete with their parent on the validation batch, as in
    every Synalinks optimizer. `evaluate` only ever sees the training batch, and its
    budget is enforced on the host. `max_evaluations=0` is the zero-feedback setting.
    Every proposal is logged in `reports`, with the patch and its SHA-256.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ExactMatch(),
        optimizer=synalinks.optimizers.RLMOptimizer(
            language_model=synalinks.LanguageModel(model="openrouter/anthropic/claude-haiku-5.5"),
            max_evaluations=20,
        ),
    )
    ```

    Args:
        language_model (LanguageModel): The language model driving the agent.
        max_evaluations (int): `evaluate` calls per proposal (default 20).
        max_iterations (int): Agent turns per proposal (default 20).
        symmetry_checks (int): Reparametrized copies a patch is replayed on before it
            is accepted (default 2); 0 disables the transfer gate.
        nb_best_predictions (int): Best training predictions shown to the agent.
        nb_worst_predictions (int): Worst training predictions shown to the agent.
        instructions (str): Optional. The agent's instructions.
        timeout (int): Seconds per sandbox execution, agent turns and replays alike.
        sandbox_type (type): The `Sandbox` subclass for the agent and replays
            (default `MirageSandbox`).
        reasoning_effort (str): Optional. Forwarded to the agent.
        population_size (int): Size of the candidate population.
        selection (str): How the parent of a batch is selected.
        selection_temperature (float): Temperature of the softmax selection.
        name (str): Optional. The name of the optimizer.
        description (str): Optional. The description of the optimizer.
    """

    def __init__(
        self,
        language_model=None,
        max_evaluations=20,
        max_iterations=20,
        symmetry_checks=2,
        nb_best_predictions=5,
        nb_worst_predictions=5,
        instructions=None,
        timeout=60,
        sandbox_type=None,
        reasoning_effort=None,
        population_size=10,
        selection="softmax",
        selection_temperature=0.3,
        merging_rate=0.0,
        name=None,
        description=None,
        **kwargs,
    ):
        if merging_rate:
            raise ValueError(
                "`RLMOptimizer` does not merge candidates: `merging_rate` must be 0."
            )
        super().__init__(
            language_model=language_model,
            merging_rate=0.0,
            population_size=population_size,
            selection=selection,
            selection_temperature=selection_temperature,
            name=name,
            description=description,
            **kwargs,
        )
        self.max_evaluations = max_evaluations
        self.max_iterations = max_iterations
        self.symmetry_checks = symmetry_checks
        self.nb_best_predictions = nb_best_predictions
        self.nb_worst_predictions = nb_worst_predictions
        self.instructions = instructions or get_default_instructions()
        self.timeout = timeout
        self.sandbox_type = sandbox_type or MirageSandbox
        self.reasoning_effort = reasoning_effort
        schema = KerasNetwork.get_schema()
        self.network_schema = {
            **schema,
            "properties": {k: schema["properties"][k] for k in NETWORK_FIELDS},
            "required": ["architecture", "weights"],
        }
        self.network_schema.pop("$defs", None)
        self.reports = []
        self._score_lock = asyncio.Lock()  # `_lock` is taken by `Optimizer`

    @staticmethod
    def is_network(variable):
        return all(k in variable.get_json() for k in NETWORK_FIELDS)

    async def build(self, trainable_variables):
        if not any(self.is_network(v) for v in trainable_variables):
            raise ValueError(
                "`RLMOptimizer` edits `NeuralNetwork` variables; the program has none."
            )
        self.built = True

    async def select_variable_name_to_update(self, trainable_variables):
        networks = [v for v in trainable_variables if self.is_network(v)]
        return await super().select_variable_name_to_update(networks)

    def _module_of(self, variable):
        for module in self.program._flatten_modules():
            if isinstance(module, NeuralNetwork) and module.state.path == variable.path:
                return module
        raise ValueError(f"No `NeuralNetwork` owns the variable '{variable.path}'.")

    async def replay(self, patch, network):
        """Run a patch program on a network in a fresh sandbox: `(network, error)`."""
        result, _, stderr = await _run_script(
            f"{patch}\nresult = patch(inputs)",
            json.loads(json.dumps(network)),  # plain JSON, e.g. not a tracked dict
            self.network_schema,
            self.timeout,
            None,
            sandbox_type=self.sandbox_type,
        )
        if result is None:
            return None, (stderr or "the patch returned nothing")[-2000:]
        return result, None

    async def score(self, variable, network, x, y=None):
        """`(y_pred, rewards)` of the program on `x` with `network` in `variable`.

        Rewards are only computed when `y` is given. The variable and the reward
        metrics are restored afterwards. The program runs in a copy of the current
        context without its call context, so it never shares the agent's.
        """
        async with self._score_lock:  # tool calls may arrive concurrently
            saved = {k: variable.get(k) for k in NETWORK_FIELDS}
            metrics = self.save_reward_metrics()
            try:
                variable.update({k: network[k] for k in NETWORK_FIELDS if k in network})

                async def run():
                    y_pred = await self.program.predict_on_batch(x=x, training=False)
                    if y is None:
                        return y_pred, None
                    rewards = await self.program.compute_reward(x=x, y=y, y_pred=y_pred)
                    return y_pred, rewards

                context = contextvars.copy_context()
                context.run(_CALL_CONTEXT.set, None)
                return await asyncio.create_task(run(), context=context)
            finally:
                variable.update(saved)
                self.restore_reward_metrics(metrics)

    def scored_predictions(self, x, y, y_pred, rewards):
        """`(good, bad)` predictions as `ScoredPrediction` dicts, best and worst first."""
        rows = [
            {
                "inputs": _as_json(x[i]),
                "predicted_output": _as_json(y_pred[i]) if y_pred is not None else None,
                "ground_truth": _as_json(y[i]) if y is not None else None,
                "reward": None if rewards is None else float(rewards[i]),
            }
            for i in range(len(x))
        ]
        order = sorted(  # a missing reward ranks worst
            range(len(rows)),
            key=lambda i: -math.inf if rows[i]["reward"] is None else rows[i]["reward"],
        )
        best = order[::-1][: self.nb_best_predictions]
        good = [rows[i] for i in best]
        bad = [rows[i] for i in order if i not in best][: self.nb_worst_predictions]
        return good, bad

    async def mutate_candidate(
        self,
        step,
        trainable_variable,
        selected_candidate,
        x=None,
        y=None,
        y_pred=None,
        rewards=None,
        training=False,
    ):
        """One agent session on the variable's current network (the one `rewards`
        describe), then the three gates. Returns the child, or None if rejected."""
        from synalinks.src.programs.program import Program  # import cycle

        parent = {k: trainable_variable.get(k) for k in NETWORK_FIELDS}
        module = self._module_of(trainable_variable)
        n_in = load_architecture(parent).input_shape[-1]
        rewards = list(rewards) if rewards is not None else [0.0] * len(x)
        report = {"step": step, "variable": trainable_variable.path, "accepted": False}
        self.reports.append(report)
        left = [self.max_evaluations]

        async def candidate(patch):
            child, error = await self.replay(patch, parent)
            if error is None:
                error = validate_network(child, n_in, module.n_outputs, module.max_params)
            return (None, error) if error else (child, None)

        async def evaluate(patch: str) -> dict:
            """Replay a patch program on the current network and score it on the
            training batch. An invalid patch returns its error and uses no evaluation.

            Args:
                patch (str): Python source defining `def patch(network) -> network`.
            """
            try:  # never raise: `Tool` would retry, re-running the replay
                child, error = await candidate(patch)
                if error:
                    return {"error": error, "evaluations_left": left[0]}
                if left[0] <= 0:
                    return {"error": "no evaluations left", "evaluations_left": 0}
                left[0] -= 1
                child_pred, child_rewards = await self.score(
                    trainable_variable, child, x, y
                )
                _, bad = self.scored_predictions(x, y, child_pred, child_rewards)
                return {
                    "mean_reward": float(np.mean(child_rewards)),
                    "worst_predictions": bad,
                    "evaluations_left": left[0],
                }
            except Exception as e:
                return {"error": f"{type(e).__name__}: {e}", "evaluations_left": left[0]}

        agent_inputs = Input(data_model=MutationInputs)
        agent_outputs = await RecursiveLanguageModelAgent(
            data_model=WeightPatch,
            language_model=self.language_model,
            instructions=self.instructions
            + (
                "\n\n`evaluate(patch=source)` replays a patch and returns the mean "
                f"reward "
                f"on the training batch and its worst predictions. You have "
                f"{self.max_evaluations} evaluations; an invalid patch costs none."
                if self.max_evaluations
                else "\n\nYou have no evaluations: submit your best patch directly."
            ),
            tools=[Tool(evaluate)] if self.max_evaluations else None,
            recursive=False,
            max_iterations=self.max_iterations,
            timeout=self.timeout,
            reasoning_effort=self.reasoning_effort,
            sandbox_type=self.sandbox_type,
            return_inputs_with_trajectory=False,
        )(agent_inputs)
        agent = Program(inputs=agent_inputs, outputs=agent_outputs)
        good, bad = self.scored_predictions(x, y, y_pred, rewards)
        try:
            result = await agent(
                MutationInputs(
                    program_description=self.program.description or "",
                    good_predictions=good,
                    bad_predictions=bad,
                    variable_description=parent["description"],
                    current_variable=parent,
                )
            )
        except Exception as e:  # a failed session keeps the current best candidate
            report["reason"] = f"agent failed: {type(e).__name__}: {e}"
            return None
        patch = result.get("patch") if result is not None else None
        report["evaluations_used"] = self.max_evaluations - left[0]
        if not patch:
            report["reason"] = "no patch submitted"
            return None
        report["patch"] = patch
        report["sha256"] = hashlib.sha256(patch.encode()).hexdigest()

        child, error = await candidate(patch)
        if error:
            report["reason"] = f"invalid: {error}"
            return None
        child_pred, child_rewards = await self.score(trainable_variable, child, x, y)
        _, parent_rewards = await self.score(trainable_variable, parent, x, y)
        best = max(parent_rewards)
        if any(c < r for r, c in zip(parent_rewards, child_rewards) if r >= best):
            report["reason"] = (
                "retention: a sample at the parent's best reward lost reward"
            )
            return None
        for seed in range(1, self.symmetry_checks + 1):
            try:
                twin = disguise_network(parent, seed)
            except ValueError as e:
                report["transfer"] = f"unchecked: {e}"
                break
            twin_child, error = await self.replay(patch, twin)
            if error is None:
                error = validate_network(
                    twin_child, n_in, module.n_outputs, module.max_params
                )
            if error:
                report["reason"] = f"transfer: fails on a reparametrized copy: {error}"
                return None
            twin_pred, _ = await self.score(trainable_variable, twin_child, x)
            if not _same(
                [_as_json(p) for p in twin_pred], [_as_json(p) for p in child_pred]
            ):
                report["reason"] = (
                    "transfer: predicts differently on a reparametrized copy"
                )
                return None
        else:
            report["transfer"] = "passed" if self.symmetry_checks else "disabled"
        report["accepted"] = True
        return JsonDataModel(json=child, schema=self.network_schema)

    def get_config(self):
        config = super().get_config()
        config.pop("merging_rate", None)
        config.update(
            {
                "max_evaluations": self.max_evaluations,
                "max_iterations": self.max_iterations,
                "symmetry_checks": self.symmetry_checks,
                "nb_best_predictions": self.nb_best_predictions,
                "nb_worst_predictions": self.nb_worst_predictions,
                "instructions": self.instructions,
                "timeout": self.timeout,
                "sandbox_type": get_registered_name(self.sandbox_type),
                "reasoning_effort": self.reasoning_effort,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        name = config.pop("sandbox_type", None)
        config["sandbox_type"] = get_registered_object(name) if name else None
        return super().from_config(config)
