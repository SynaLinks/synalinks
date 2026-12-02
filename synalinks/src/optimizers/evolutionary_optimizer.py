# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import inspect

import numpy as np

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import out_mask_json
from synalinks.src.backend.common import numpy as np_backend
from synalinks.src.backend.config import python_rng
from synalinks.src.optimizers.optimizer import CANDIDATE_METADATA_KEYS
from synalinks.src.optimizers.optimizer import Optimizer
from synalinks.src.saving import serialization_lib


@synalinks_export("synalinks.optimizers.EvolutionaryOptimizer")
class EvolutionaryOptimizer(Optimizer):
    """Abstract base class for evolutionary LLM-based optimizers.

    Evolutionary optimizers use LLMs for mutation and crossover operations,
    with configurable selection strategies for choosing candidates to evolve.

    Subclasses must implement:
        - `build()`: Build mutation and crossover programs
        - `mutate_candidate()`: Apply mutation to generate a new candidate
        - `merge_candidate()`: Apply crossover to merge two candidates

    Args:
        language_model (LanguageModel): The language model to use for
            mutation and crossover.
        mutation_temperature (float): The temperature for the LM calls of
            the mutation programs.
        crossover_temperature (float): The temperature for the LM calls of
            the crossover programs.
        selection (str): The method to select the candidate to evolve at the
            beginning of a batch between ['random', 'best', 'softmax'].
            (Default to 'softmax').
        selection_temperature (float): The temperature for softmax selection.
            Used only when `selection='softmax'`. Lower values concentrate
            selection on high-reward candidates, higher values make selection
            more uniform (Default 0.3).
        merging_rate (float): Probability that a proposal is a crossover rather
            than a mutation, constant over training.
            Default 0.05: about one proposal in twenty is a crossover of two
            candidates once the population holds at least two; mutation otherwise.
        population_size (int): The maximum number of best candidates to keep
            during the optimization process.
        name (str): Optional name for the optimizer instance.
        description (str): Optional description of the optimizer instance.
    """

    def __init__(
        self,
        language_model=None,
        mutation_temperature=0.3,
        crossover_temperature=0.3,
        selection="softmax",
        selection_temperature=0.3,
        merging_rate=0.05,
        population_size=10,
        reward_uncertainty=0.25,
        name=None,
        description=None,
        **kwargs,
    ):
        super().__init__(
            population_size=population_size,
            reward_uncertainty=reward_uncertainty,
            name=name,
            description=description,
            **kwargs,
        )
        self.merging_rate = merging_rate
        self.language_model = language_model
        self.mutation_temperature = mutation_temperature
        self.crossover_temperature = crossover_temperature

        selections = ["best", "random", "softmax"]
        if selection not in selections:
            raise ValueError(f"Parameter `selection` should be between {selections}")
        self.selection = selection
        self.selection_temperature = selection_temperature

        self.mutation_programs = {}
        self.crossover_programs = {}

    def select_candidate(self, candidates):
        """Select a candidate from the list based on the selection strategy.

        Args:
            candidates (list): List of candidate dictionaries with 'reward' key

        Returns:
            The selected candidate, or None if the list is empty
        """
        if not candidates:
            return None

        if self.selection == "random":
            return python_rng.choice(candidates)
        elif self.selection == "best":
            return sorted(
                candidates,
                key=self.candidate_score,
                reverse=True,
            )[0]
        elif self.selection == "softmax":
            rewards = np_backend.convert_to_tensor(
                [self.candidate_score(candidate) for candidate in candidates]
            )
            scaled_rewards = rewards / self.selection_temperature
            exp_rewards = np_backend.exp(scaled_rewards - np_backend.max(scaled_rewards))
            probabilities = exp_rewards / np_backend.sum(exp_rewards)
            return np.random.choice(
                candidates,
                size=1,
                replace=False,
                p=probabilities,
            ).tolist()[0]

    async def on_batch_begin(
        self,
        step,
        epoch,
        trainable_variables,
    ):
        """Called at the beginning of a batch.

        Implements selection strategies for choosing which candidate to evolve.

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
                    best_candidate = self.select_candidate(best_candidates)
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

    def _operator_kwargs(self, method, rewards):
        """Keyword arguments for `mutate_candidate` / `merge_candidate`.

        `rewards` is forwarded only when the implementation accepts it, so
        subclasses written against the older signature keep working.
        """
        parameters = inspect.signature(method).parameters
        accepts = "rewards" in parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )
        return {"rewards": rewards} if accepts else {}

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
        """Generate new candidates using mutation or crossover strategy.

        This method selects which variable to update, chooses between mutation
        and crossover based on merging_rate, and applies the appropriate operation.

        Args:
            step (int): The current training step
            trainable_variables (list): List of trainable variables to optimize
            x: Input data batch
            y: Ground truth data batch
            y_pred: Predicted outputs from the current model
            rewards: Per-sample rewards of `y_pred` (optional)
            training (bool): Whether in training mode
        """
        variable_name_to_update = await self.select_variable_name_to_update(
            trainable_variables,
        )

        strategy = await self.select_evolving_strategy()

        for trainable_variable in trainable_variables:
            if trainable_variable.name == variable_name_to_update:
                best_candidates = trainable_variable.get("best_candidates")
                selected_candidate = self.select_candidate(best_candidates)

                # On the very first training step `best_candidates` is still
                # empty (it is populated downstream by `maybe_add_candidate`).
                # Fall back to a seed candidate so mutation/crossover has
                # something to work with, mirroring the same fallback used in
                # `on_batch_begin`.
                if selected_candidate is None:
                    seed_candidates = trainable_variable.get("seed_candidates")
                    if seed_candidates:
                        selected_candidate = python_rng.choice(seed_candidates)

                if strategy == "mutation":
                    new_candidate = await self.mutate_candidate(
                        step,
                        trainable_variable,
                        selected_candidate,
                        x=x,
                        y=y,
                        y_pred=y_pred,
                        **self._operator_kwargs(self.mutate_candidate, rewards),
                        training=training,
                    )
                elif strategy == "crossover":
                    if len(best_candidates) >= 2:
                        # Select another candidate for crossover
                        other_candidate = await self.select_candidate_to_merge(
                            step,
                            trainable_variable,
                        )
                        new_candidate = await self.merge_candidate(
                            step,
                            trainable_variable,
                            selected_candidate,
                            other_candidate,
                            x=x,
                            y=y,
                            y_pred=y_pred,
                            **self._operator_kwargs(self.merge_candidate, rewards),
                            training=training,
                        )
                    else:
                        # Fallback to mutation if not enough candidates to merge
                        new_candidate = await self.mutate_candidate(
                            step,
                            trainable_variable,
                            selected_candidate,
                            x=x,
                            y=y,
                            y_pred=y_pred,
                            **self._operator_kwargs(self.mutate_candidate, rewards),
                            training=training,
                        )

                await self.assign_candidate(
                    trainable_variable,
                    new_candidate=new_candidate,
                )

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
        """Apply mutation to generate a new candidate.

        Subclasses must implement this method to define their mutation logic.

        Args:
            step (int): The current training step
            trainable_variable: The trainable variable (for metadata access)
            selected_candidate: The selected candidate to mutate
            x: Input data batch
            y: Ground truth data batch
            y_pred: Predicted outputs from the current model
            training (bool): Whether in training mode

        Returns:
            The mutated candidate
        """
        raise NotImplementedError(
            "EvolutionaryOptimizer subclasses must implement `mutate_candidate()`."
        )

    async def merge_candidate(
        self,
        step,
        trainable_variable,
        current_candidate,
        other_candidate,
        x=None,
        y=None,
        y_pred=None,
        rewards=None,
        training=False,
    ):
        """Apply crossover to merge two selected candidates.

        Subclasses must implement this method to define their crossover logic.

        Args:
            step (int): The current training step
            trainable_variable: The trainable variable (for metadata access)
            current_candidate: First selected candidate to merge
            other_candidate: Second selected candidate to merge
            x: Input data batch
            y: Ground truth data batch
            y_pred: Predicted outputs from the current model
            training (bool): Whether in training mode

        Returns:
            The merged candidate
        """
        raise NotImplementedError(
            "EvolutionaryOptimizer subclasses must implement `merge_candidate()`."
        )

    async def select_evolving_strategy(self):
        """Select between mutation and crossover.

        Crossover is chosen with probability `merging_rate`, mutation
        otherwise. (An earlier version scaled the probability by the number of
        completed epochs, which made crossover certain after `1 / merging_rate`
        epochs.)

        Returns:
            str: Either "mutation" or "crossover"
        """
        if python_rng.random() < self.merging_rate:
            return "crossover"
        return "mutation"

    def get_config(self):
        base_config = super().get_config()
        config = {
            "merging_rate": self.merging_rate,
            "mutation_temperature": self.mutation_temperature,
            "crossover_temperature": self.crossover_temperature,
            "selection": self.selection,
            "selection_temperature": self.selection_temperature,
        }
        language_model_config = {
            "language_model": serialization_lib.serialize_synalinks_object(
                self.language_model,
            )
        }
        return {**base_config, **config, **language_model_config}

    @classmethod
    def from_config(cls, config):
        language_model = serialization_lib.deserialize_synalinks_object(
            config.pop("language_model"),
        )
        return cls(language_model=language_model, **config)
