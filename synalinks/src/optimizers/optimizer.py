# Modified from: keras/src/ops/optimizer.py
# Original authors: François Chollet et al. (Keras Team)
# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import copy
import math

import docstring_parser
import numpy as np

from synalinks.src import backend
from synalinks.src.backend import DataModel
from synalinks.src.backend import Trainable
from synalinks.src.backend.common import numpy as np_backend
from synalinks.src.backend.common.json_utils import out_mask_json
from synalinks.src.backend.config import python_rng
from synalinks.src.initializers import Empty
from synalinks.src.metrics import Metric
from synalinks.src.modules import Module
from synalinks.src.rewards.reward import reduce_rewards
from synalinks.src.saving.synalinks_saveable import SynalinksSaveable
from synalinks.src.utils import python_utils
from synalinks.src.utils import tracking
from synalinks.src.utils.naming import auto_name


class Iterations(DataModel):
    iterations: int = 0
    epochs: int = 0


# Keys a stored candidate carries on top of its trainable content. They are
# masked out before a candidate is compared to another one or written back
# into a variable.
CANDIDATE_METADATA_KEYS = ["reward", "reward_count"]


class Optimizer(SynalinksSaveable):
    """Optimizer base class: all Synalinks optimizers inherit from this class.

    This abstract base class provides the common infrastructure for all
    optimizers in Synalinks.

    Concrete optimizer implementations must inherit from this class and implement
    the `propose_new_candidates()` method with their specific optimization logic.

    Args:
        population_size (int): The maximum number of best candidates to keep
            during the optimization process.
        sampling_temperature (float): The temperature for softmax sampling of
            which trainable variable to update at each step in
            `select_variable_name_to_update`. Lower values concentrate updates
            on under-visited / low-reward variables, higher values make the
            choice more uniform (Default 0.3).
        name (str): Optional. The name of the optimizer.
        description (str): Optional. The description of the optimizer.
    """

    def __init__(
        self,
        population_size=10,
        sampling_temperature=0.3,
        reward_uncertainty=0.25,
        name=None,
        description=None,
        **kwargs,
    ):
        """Initialize the base optimizer.

        Sets up the optimizer's internal state, variable tracking, and naming.

        Args:
            population_size (int): The maximum number of best candidates to keep
                during the optimization process.
            sampling_temperature (float): The temperature for softmax sampling
                of which trainable variable to update at each step.
            reward_uncertainty (float): Standard deviation of the reward of a
                single sample, used to rank candidates by a lower confidence
                bound `reward - reward_uncertainty / sqrt(reward_count)` so a
                candidate scored on a few samples does not outrank one scored
                on many on a near-tie. 0 disables it.
            name (str): Optional name for the optimizer instance
            description (str): Optional description for the optimizer
            **kwargs (keyword params): Additional arguments (will raise error if provided)

        Raises:
            ValueError: If unexpected keyword arguments are provided
        """
        self._lock = False

        if kwargs:
            raise ValueError(f"Argument(s) not recognized: {kwargs}")

        self.population_size = population_size
        self.sampling_temperature = sampling_temperature
        self.reward_uncertainty = reward_uncertainty

        if name is None:
            name = auto_name(self.__class__.__name__)
        self.name = name

        if description is None:
            if self.__class__.__doc__:
                description = docstring_parser.parse(
                    self.__class__.__doc__
                ).short_description
            else:
                description = ""
        self.description = description

        self.built = False
        # The variables' contents each validation pass of the step measured,
        # with its logs (`measure`): what `validation_logs` reuses.
        self.validations = []
        self._program = None

        self._initialize_tracker()

        with backend.name_scope(self.name, caller=self):
            iterations = backend.Variable(
                initializer=Empty(data_model=Iterations),
                data_model=Iterations,
                trainable=False,
                name="iterations_" + self.name,
            )
        self._iterations = iterations

    @property
    def iterations(self):
        """Get the current iteration count.

        Returns:
            (int): Number of optimization iterations performed
        """
        return self._iterations.get("iterations")

    @property
    def epochs(self):
        """Get the current epoch number.

        Returns:
            (int): Number of epochs performed
        """
        return self._iterations.get("epochs")

    def increment_iterations(self):
        """Increment the iteration counter by 1.

        This method is called after each optimization step to track progress.
        """
        iterations = self._iterations.get("iterations")
        self._iterations.update({"iterations": iterations + 1})

    def increment_epochs(self):
        """Increment the epoch counter by 1.

        This method is called after each epoch step to track progress.
        """
        iterations = self._iterations.get("epochs")
        self._iterations.update({"epochs": iterations + 1})

    def set_program(self, program):
        """Set the program that this optimizer will optimize.

        The program contains the model/pipeline that the optimizer will work on.

        Args:
            program (Program): The Synalinks program to optimize
        """
        self._program = program

    @property
    def program(self):
        """Get the program associated with this optimizer.

        Returns:
            (Program): The Synalinks program being optimized, or None if not set
        """
        return self._program

    @property
    def reward_tracker(self):
        """Get the reward tracker from the associated program.

        The reward tracker monitors the performance/rewards during optimization.

        Returns:
            (RewardTracker): The reward tracker from the program, or None if
                no program is set.
        """
        if self._program:
            return self._program._reward_tracker
        return None

    @tracking.no_automatic_dependency_tracking
    def _initialize_tracker(self):
        if hasattr(self, "_tracker"):
            return

        trainable_variables = []
        non_trainable_variables = []
        modules = []
        self._tracker = tracking.Tracker(
            {
                "trainable_variables": (
                    lambda x: isinstance(x, backend.Variable) and x.trainable,
                    trainable_variables,
                ),
                "non_trainable_variables": (
                    lambda x: isinstance(x, backend.Variable) and not x.trainable,
                    non_trainable_variables,
                ),
                "modules": (
                    lambda x: isinstance(x, Module) and not isinstance(x, Metric),
                    modules,
                ),
            },
            exclusions={"non_trainable_variables": ["trainable_variables"]},
        )
        self._trainable_variables = trainable_variables
        self._non_trainable_variables = non_trainable_variables
        self._modules = modules

    def __setattr__(self, name, value):
        # Track Variables, Modules, Metrics.
        if name != "_tracker":
            if not hasattr(self, "_tracker"):
                self._initialize_tracker()
            value = self._tracker.track(value)
        return super().__setattr__(name, value)

    @property
    def variables(self):
        return self._non_trainable_variables[:] + self._trainable_variables[:]

    @property
    def non_trainable_variables(self):
        return self._non_trainable_variables[:]

    @property
    def trainable_variables(self):
        variables = []
        for module in self._modules:
            variables.extend(module.trainable_variables)
        return variables

    def _check_super_called(self):
        if not hasattr(self, "_lock"):
            raise RuntimeError(
                f"In optimizer '{self.__class__.__name__}', you forgot to call "
                "`super().__init__()` as the first statement "
                "in the `__init__()` method. "
                "Go add it!"
            )

    def candidate_score(self, candidate):
        """Lower confidence bound of a candidate's reward.

        `reward - reward_uncertainty / sqrt(reward_count)`: the stored reward is
        a mean over `reward_count` samples, so a candidate measured on few
        samples is discounted more than one measured on many.

        Args:
            candidate (dict): A stored candidate with `reward` and `reward_count`.

        Returns:
            (float): The score used to rank candidates.
        """
        reward = float(candidate.get("reward", 0.0) or 0.0)
        count = max(1, int(candidate.get("reward_count", 1) or 1))
        return reward - self.reward_uncertainty / math.sqrt(count)

    def find_candidate(self, trainable_variable, content=None):
        """The stored candidate whose content matches `content` (default: the
        variable's current content), or None when it is not in the population."""
        mask = list(Trainable.keys()) + CANDIDATE_METADATA_KEYS
        if content is None:
            content = out_mask_json(trainable_variable.get_json(), mask=mask)
        candidates = trainable_variable.get("candidates")
        best_candidates = trainable_variable.get("best_candidates")
        for candidate in candidates + best_candidates:
            if out_mask_json(candidate, mask=mask) == content:
                return candidate
        return None

    @staticmethod
    def fold_reward(candidate, reward, weight=1):
        """Merge a measurement (mean over `weight` samples) into a candidate's
        sample-weighted running mean, in place."""
        count = int(candidate.get("reward_count", 1) or 1)
        weight = max(1, int(weight or 1))
        candidate["reward"] = (
            float(candidate.get("reward", 0.0) or 0.0) * count + float(reward) * weight
        ) / (count + weight)
        candidate["reward_count"] = count + weight

    def assign_validation_reward(self, trainable_variables, logs=None, val_size=None):
        """Fold the epoch-end validation reward into the candidate it measured.

        The trainer validates the program at the end of the epoch with the
        candidate that `on_batch_end` promoted into each variable. That score
        is exact for `val_size` samples, so it is merged into the candidate's
        running mean with that weight, replacing the noisy minibatch estimate
        the candidate was promoted on.

        Args:
            trainable_variables (list): The list of trainable variables.
            logs (dict): The epoch logs, read for `val_reward`.
            val_size (int): Number of validation samples behind `val_reward`.
        """
        if not logs or logs.get("val_reward") is None:
            return
        reward = logs["val_reward"]
        compile_reward = getattr(self.program, "_compile_reward", None)
        if getattr(compile_reward, "reduction", None) == "sum" and val_size:
            reward /= val_size  # Candidates hold per-sample means.
        for trainable_variable in trainable_variables:
            candidate = self.find_candidate(trainable_variable)
            if candidate is not None:
                self.fold_reward(candidate, reward, weight=val_size or 1)

    async def select_variable_name_to_update(self, trainable_variables):
        rewards = []
        for trainable_variable in trainable_variables:
            nb_visit = trainable_variable.get("nb_visit")
            cumulative_reward = trainable_variable.get("cumulative_reward")
            if nb_visit == 0:
                variable_reward = 100000
            else:
                variable_reward = cumulative_reward / nb_visit
            rewards.append(variable_reward)
        rewards = np_backend.convert_to_tensor(rewards)
        inverted_rewards = -rewards
        scaled_rewards = inverted_rewards / self.sampling_temperature
        exp_rewards = np_backend.exp(scaled_rewards - np_backend.max(scaled_rewards))
        probabilities = exp_rewards / np_backend.sum(exp_rewards)
        selected_variable = np.random.choice(
            trainable_variables,
            size=1,
            replace=False,
            p=probabilities,
        ).tolist()[0]
        return selected_variable.name

    async def select_candidate_to_merge(
        self,
        step,
        trainable_variable,
        current_candidate,
    ):
        """Select the candidate to merge with `current_candidate`.

        Args:
            step (int): The training step.
            trainable_variable (Variable): The variable being optimized.
            current_candidate (dict): The candidate already selected for the
                merge, excluded so a candidate is never merged with itself.

        Returns:
            (dict): Another best candidate, or None if there is none.
        """
        other_candidates = [
            candidate
            for candidate in trainable_variable.get("best_candidates")
            if candidate != current_candidate
        ]
        if other_candidates:
            return python_rng.choice(other_candidates)
        return None

    async def on_train_begin(
        self,
        trainable_variables,
    ):
        """Called at the beginning of the training

        Args:
            trainable_variables (list): The list of trainable variables.
        """
        mask = list(Trainable.keys())
        mask.remove("examples")

        for trainable_variable in trainable_variables:
            seed_candidates = trainable_variable.get("seed_candidates")
            masked_variable = out_mask_json(
                trainable_variable.get_json(),
                mask=mask,
            )
            if not seed_candidates:
                seed_candidates.append(
                    {
                        **masked_variable,
                    }
                )
            trainable_variable.update(
                {
                    "candidates": [],
                    "best_candidates": [],
                }
            )

    async def on_train_end(
        self,
        trainable_variables,
    ):
        """Called at the end of the training

        Args:
            trainable_variables (list): The list of trainable variables
        """
        for variable in trainable_variables:
            candidates = variable.get("candidates")
            best_candidates = variable.get("best_candidates")
            all_candidates = candidates + best_candidates
            if not all_candidates:
                continue
            # Ranked like every other selection: few-sample rewards discounted.
            best_candidate = max(all_candidates, key=self.candidate_score)
            best_candidate = out_mask_json(
                best_candidate,
                mask=CANDIDATE_METADATA_KEYS,
            )
            variable.update(
                {
                    **best_candidate,
                },
            )

    async def on_epoch_begin(
        self,
        epoch,
        trainable_variables,
    ):
        """Called at the beginning of an epoch

        Args:
            epoch (int): The epoch number
            trainable_variables (list): The list of trainable variables
        """
        for trainable_variable in trainable_variables:
            trainable_variable.update(
                {
                    "predictions": [],
                    "candidates": [],
                }
            )

    async def on_epoch_end(
        self,
        epoch,
        trainable_variables,
        logs=None,
        val_size=None,
    ):
        """Called at the end of an epoch

        Args:
            epoch (int): The epoch number
            trainable_variables (list): The list of trainable variables
            logs (dict): Optional. The epoch logs; `val_reward` is folded into
                the promoted candidate (see `assign_validation_reward`).
            val_size (int): Optional. Number of validation samples behind
                `val_reward`.
        """
        self.assign_validation_reward(trainable_variables, logs=logs, val_size=val_size)
        mask = list(Trainable.keys())
        mask.remove("examples")

        for trainable_variable in trainable_variables:
            candidates = trainable_variable.get("candidates")
            best_candidates = trainable_variable.get("best_candidates")
            all_candidates = candidates + best_candidates
            if not all_candidates:
                continue  # Every step failed: the variable keeps its state.
            sorted_candidates = sorted(
                all_candidates,
                key=self.candidate_score,
                reverse=True,
            )
            selected_candidates = sorted_candidates[: self.population_size]
            trainable_variable.update(
                {
                    "best_candidates": selected_candidates,
                }
            )
            best_candidate = selected_candidates[0]
            best_candidate = out_mask_json(
                best_candidate,
                mask=CANDIDATE_METADATA_KEYS,
            )
            trainable_variable.update(
                {
                    **best_candidate,
                },
            )
            history = trainable_variable.get("history")
            if not history or history[-1] != best_candidate:
                history.append(best_candidate)
                trainable_variable.update({"history": history})
        self.increment_epochs()

    async def on_batch_begin(
        self,
        step,
        epoch,
        trainable_variables,
    ):
        """Called at the beginning of a batch

        Args:
            step (int): The batch number
            epoch (int): The epoch number
            trainable_variables (list): The list of trainable variables
        """
        for trainable_variable in trainable_variables:
            best_candidates = trainable_variable.get("best_candidates")
            if epoch == 0:
                seed_candidates = trainable_variable.get("seed_candidates")
                if len(seed_candidates) > 0:
                    seed_candidate = python_rng.choice(seed_candidates)
                    trainable_variable.update(
                        {
                            **seed_candidate,
                        },
                    )
            else:
                if len(best_candidates) > 0:
                    best_candidate = python_rng.choice(best_candidates)
                    best_candidate = out_mask_json(
                        best_candidate,
                        mask=CANDIDATE_METADATA_KEYS,
                    )
                    trainable_variable.update(
                        {
                            **best_candidate,
                        },
                    )
                else:
                    seed_candidates = trainable_variable.get("seed_candidates")
                    if len(seed_candidates) > 0:
                        seed_candidate = python_rng.choice(seed_candidates)
                        trainable_variable.update(
                            {
                                **seed_candidate,
                            },
                        )
            trainable_variable.update(
                {
                    "nb_visit": 0,
                    "cumulative_reward": 0.0,
                },
            )

    async def on_batch_end(
        self,
        step,
        epoch,
        trainable_variables,
    ):
        """Called at the end of a batch

        Args:
            step (int): The batch number
            epoch (int): The epoch number
            trainable_variables (list): The list of trainable variables
        """
        for trainable_variable in trainable_variables:
            candidates = trainable_variable.get("candidates")
            best_candidates = trainable_variable.get("best_candidates")
            all_candidates = candidates + best_candidates
            if len(all_candidates) > 0:
                sorted_candidates = sorted(
                    all_candidates,
                    key=self.candidate_score,
                    reverse=True,
                )
                best_candidate = sorted_candidates[0]
                best_candidate = out_mask_json(
                    best_candidate,
                    mask=CANDIDATE_METADATA_KEYS,
                )
                trainable_variable.update(
                    {
                        **best_candidate,
                    },
                )
        self.increment_iterations()

    async def optimize(
        self,
        step,
        trainable_variables,
        x=None,
        y=None,
        val_x=None,
        val_y=None,
    ):
        """Method for performing optimization.

        Args:
            step (int): The training step.
            trainable_variables (list): Variables to be optimized
            x (np.ndarray): Training batch input data. Must be array-like.
            y (np.ndarray): Training batch target data. Must be array-like.
            val_x (np.ndarray): Input validation data. Must be array-like.
            val_y (np.ndarray): Target validation data. Must be array-like.
        """
        self._check_super_called()
        if not self.built:
            await self.build(trainable_variables)

        # Per-output reward logs keep only the last validation pass, like `reward`.
        compile_reward = getattr(self.program, "_compile_reward", None)
        reward_metrics = compile_reward.metrics if compile_reward is not None else []
        saved = {
            id(m): [copy.deepcopy(v.get_json()) for v in m.variables]
            for m in reward_metrics
        }

        def restore_reward_metrics():
            for metric in compile_reward.metrics if compile_reward is not None else []:
                if id(metric) not in saved:
                    metric.reset_state()  # Built during this step.
                    continue
                for variable, state in zip(metric.variables, saved[id(metric)]):
                    variable.assign(state)

        y_pred = await self.program.predict_on_batch(
            x=x,
            training=True,
        )

        rewards = await self.program.compute_reward(
            x=x,
            y=y,
            y_pred=y_pred,
        )

        await self.assign_reward_to_predictions(
            trainable_variables,
            rewards=rewards,
        )
        train_rewards = rewards
        self.observe_training_batch(x=x, y=y, y_pred=y_pred, rewards=rewards)
        reduction = compile_reward.reduction if compile_reward is not None else "mean"
        # Folded as per-sample means: a sum over n samples is not comparable.
        reduction = "mean" if reduction == "sum" else reduction
        val_weight = len(val_x) if val_x is not None else 1
        mask = list(Trainable.keys()) + CANDIDATE_METADATA_KEYS
        self.validations = []

        # Score the parent (the candidate `on_batch_begin` put in the variables)
        # on the validation minibatch, so its running mean keeps accumulating
        # measurements and the child below is compared on the same samples.
        # Only candidates already in the population are refreshed: a seed that
        # was never proposed is not added, so the population only grows through
        # proposals.
        parents = [
            out_mask_json(trainable_variable.get_json(), mask=mask)
            for trainable_variable in trainable_variables
        ]
        known_parents = [
            self.find_candidate(trainable_variable, content=content)
            for trainable_variable, content in zip(trainable_variables, parents)
        ]
        val_y_pred = None
        if any(candidate is not None for candidate in known_parents):
            val_y_pred = await self.program.predict_on_batch(
                x=val_x,
                training=False,
            )
            restore_reward_metrics()
            rewards = await self.program.compute_reward(
                x=val_x,
                y=val_y,
                y_pred=val_y_pred,
            )
            scalar_reward = reduce_rewards(rewards, reduction)
            for candidate in known_parents:
                if candidate is not None:
                    self.fold_reward(candidate, scalar_reward, weight=val_weight)
            self.validations.append(
                (parents, await self.measure(val_x, val_y, val_y_pred, rewards))
            )

        await self.propose_new_candidates(
            step,
            trainable_variables,
            x=x,
            y=y,
            y_pred=y_pred,
            rewards=train_rewards,
            training=True,
        )

        # Score the child on the same minibatch, unless the proposal left the
        # variables unchanged (a failed or duplicate proposal): the parent's
        # measurement then stands and is not counted twice.
        children = [
            out_mask_json(trainable_variable.get_json(), mask=mask)
            for trainable_variable in trainable_variables
        ]
        if children != parents or val_y_pred is None:
            val_y_pred = await self.program.predict_on_batch(
                x=val_x,
                training=False,
            )
            restore_reward_metrics()
            rewards = await self.program.compute_reward(
                x=val_x,
                y=val_y,
                y_pred=val_y_pred,
            )
            scalar_reward = reduce_rewards(rewards, reduction)
            self.validations.append(
                (children, await self.measure(val_x, val_y, val_y_pred, rewards))
            )
            for trainable_variable in trainable_variables:
                await self.maybe_add_candidate(
                    step,
                    trainable_variable,
                    reward=scalar_reward,
                    weight=val_weight,
                )

        if self.trainable_variables:
            await self.assign_reward_to_predictions(
                self.trainable_variables,
                rewards=rewards,
            )

        await self.reward_tracker.update_state(rewards)
        metrics = await self.program.compute_metrics(val_x, val_y, val_y_pred)
        return metrics

    async def measure(self, x, y, y_pred, rewards=None):
        """The validation logs of the predictions `y_pred` of `x`:
        `val_reward` and a `val_` log per compiled metric, as the epoch's
        validation names them. They are measured by themselves: the
        program's metrics are left as they were. Without `rewards`, the
        predictions are judged.

        Returns:
            (dict): The validation logs.
        """
        metrics = []
        for metric in self.program.metrics:
            metrics.extend(getattr(metric, "metrics", None) or [metric])
        saved = {
            id(m): (
                [copy.deepcopy(v.get_json()) for v in m.variables],
                {k: copy.copy(v) for k, v in vars(m).items() if "baseline" in k},
            )
            for m in metrics
        }
        logs = {}
        try:
            if rewards is None:
                rewards = await self.program.compute_reward(x=x, y=y, y_pred=y_pred)
            compiled = self.program._compile_metrics
            if compiled is not None:
                compiled.reset_state()
                await compiled.update_state_batch(
                    y, y_pred, None if x is None else list(x)
                )
                for name, result in compiled.result().items():
                    logs.update(result if isinstance(result, dict) else {name: result})
        finally:
            for metric in self.program.metrics:
                for m in getattr(metric, "metrics", None) or [metric]:
                    if id(m) not in saved:
                        m.reset_state()  # Built during this measure.
                        continue
                    states, baselines = saved[id(m)]
                    for variable, state in zip(m.variables, states):
                        variable.assign(state)
                    for name, value in baselines.items():
                        setattr(m, name, value)
        compile_reward = getattr(self.program, "_compile_reward", None)
        reduction = compile_reward.reduction if compile_reward is not None else "mean"
        return python_utils.pythonify_logs(
            {
                "val_reward": reduce_rewards(rewards, reduction),
                **{f"val_{name}": value for name, value in logs.items()},
            }
        )

    async def validation_logs(self, trainable_variables, val_x=None, val_y=None):
        """The validation logs (`measure`) of the program as `on_batch_end`
        left it: those of the step's validation pass that measured these
        contents, else of a new pass on `val_x`.

        Args:
            trainable_variables (list): The variables the step optimized.
            val_x (np.ndarray): The validation inputs the step scored on.
            val_y (np.ndarray): Their targets.

        Returns:
            (dict): The validation logs, empty without validation data.
        """
        if val_x is None:
            return {}
        mask = list(Trainable.keys()) + CANDIDATE_METADATA_KEYS
        contents = [
            out_mask_json(trainable_variable.get_json(), mask=mask)
            for trainable_variable in trainable_variables
        ]
        for measured, logs in self.validations:
            if measured == contents:
                return logs
        val_y_pred = await self.program.predict_on_batch(x=val_x, training=False)
        return await self.measure(val_x, val_y, val_y_pred)

    def observe_training_batch(self, x=None, y=None, y_pred=None, rewards=None):
        """Hook called with every judged training batch and its per-sample
        rewards, before candidates are proposed. The base implementation does
        nothing; optimizers may keep per-sample statistics (see OMEGA's
        hard-example memory)."""
        return None

    async def propose_new_candidates(
        self,
        step,
        trainable_variables,
        x=None,
        y=None,
        y_pred=None,
        rewards=None,
        training=False,
    ):
        raise NotImplementedError(
            "Optimizer subclasses must implement the `propose_new_candidates()` method."
        )

    async def assign_reward_to_predictions(
        self,
        trainable_variables,
        rewards=None,
    ):
        """Assign per-sample rewards to predictions.

        This method updates all predictions in trainable variables that have
        None as their reward value. It's typically called after computing
        rewards for a batch of predictions.

        Args:
            trainable_variables (list): Variables containing predictions.
            rewards (list[float]): Per-sample reward values to assign. A
                prediction gets the reward of the sample it was made for (its
                `sample` index), or the reward at its position when untagged.
        """
        if not rewards:
            rewards = [0.0]
        for trainable_variable in trainable_variables:
            current_predictions = trainable_variable.get("current_predictions")
            predictions = trainable_variable.get("predictions")
            unassigned = [p for p in current_predictions if p["reward"] is None]
            for i, p in enumerate(unassigned):
                # By sample: predictions come in completion order, some missing.
                index = p.pop("sample", None)
                index = i if index is None else index
                if index < len(rewards):
                    p["reward"] = rewards[index]
            # `nb_visit` / `cumulative_reward` are the per-batch struggle signal
            # read by `select_variable_name_to_update`: they reflect ONLY this
            # batch's predictions for this variable (reset, not accumulated), so
            # the next selection picks whichever module struggled in THIS batch;
            # a different variable can win each batch. Skip the update when
            # this pass produced no predictions for the variable (e.g. the
            # validation assign pass, where `current_predictions` is empty) so
            # the train-batch signal isn't wiped out.
            scored = [p["reward"] for p in current_predictions if p["reward"] is not None]
            if scored:
                trainable_variable.update(
                    {
                        "nb_visit": len(scored),
                        "cumulative_reward": float(sum(scored)),
                    }
                )
            trainable_variable.update(
                {
                    "predictions": predictions + current_predictions,
                    "current_predictions": [],
                }
            )

    async def assign_candidate(
        self,
        trainable_variable,
        new_candidate=None,
        examples=None,
    ):
        """Assign a new candidate configuration to a trainable variable.

        This method updates a variable with either a complete new candidate
        or just new examples for few-shot learning.

        Args:
            trainable_variable (Variable): The variable to update
            new_candidate (JsonDataModel): New candidate (optional)
            examples (list): New examples for few-shot learning (optional)
        """
        if new_candidate:
            if examples:
                # Update with both new candidate and examples
                trainable_variable.update(
                    {
                        **new_candidate.get_json(),
                        "examples": examples,
                    },
                )
            else:
                # Update with just new candidate
                trainable_variable.update(
                    {
                        **new_candidate.get_json(),
                    },
                )
        elif examples:
            # Update with just new examples
            trainable_variable.update(
                {
                    "examples": examples,
                },
            )

    async def maybe_add_candidate(
        self,
        step,
        trainable_variable,
        new_candidate=None,
        examples=None,
        reward=None,
        weight=1,
    ):
        """Add a candidate, or fold a new measurement into a known one.

        Args:
            step (int): The training step.
            trainable_variable (Variable): The variable to add candidate to.
            new_candidate (dict): New candidate configuration (optional).
            examples (list): New examples for few-shot learning (optional).
            reward (float): The measured reward (a mean over `weight` samples).
            weight (int): Number of samples behind `reward`; the candidate's
                stored reward is the sample-weighted running mean and
                `reward_count` the total number of samples.
        """
        if not reward:
            reward = 0.0
        mask = list(Trainable.keys()) + CANDIDATE_METADATA_KEYS
        if new_candidate:
            new_candidate = out_mask_json(
                new_candidate.get_json(),
                mask=mask,
            )
        else:
            new_candidate = out_mask_json(
                trainable_variable.get_json(),
                mask=mask,
            )
        if not examples:
            examples = trainable_variable.get("examples")

        candidates = trainable_variable.get("candidates")
        best_candidates = trainable_variable.get("best_candidates")
        all_candidates = best_candidates + candidates
        for candidate in all_candidates:
            if out_mask_json(candidate, mask=mask) == new_candidate:
                # Already known: each reward is a noisy minibatch estimate, so
                # fold the new measurement into a running mean instead of
                # keeping whichever draw came first.
                self.fold_reward(candidate, reward, weight=weight)
                return
        candidates.append(
            {
                **new_candidate,
                "examples": examples,
                "reward": reward,
                "reward_count": max(1, int(weight or 1)),
            }
        )

    def get_config(self):
        return {
            "population_size": self.population_size,
            "sampling_temperature": self.sampling_temperature,
            "reward_uncertainty": self.reward_uncertainty,
            "name": self.name,
            "description": self.description,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)

    def __repr__(self):
        return f"<Optimizer name={self.name} description={self.description}>"
