# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import inspect
from unittest.mock import AsyncMock

import synalinks
from synalinks.src import testing


async def my_reward(y_true, y_pred):
    """My own reward summary.

    Longer explanation.
    """
    return 1.0


@synalinks.saving.register_synalinks_serializable()
async def calculate(expression: str):
    """Evaluate an arithmetic expression.

    Args:
        expression (str): The expression to evaluate.
    """
    return {"result": None}


class DocstringSummaryTest(testing.TestCase):
    def test_reward_and_metric_summaries_are_one_full_line(self):
        """The summary line is the user-facing description: one complete line."""
        for namespace in (synalinks.rewards, synalinks.metrics):
            for name, obj in vars(namespace).items():
                if not (inspect.isclass(obj) or inspect.isfunction(obj)):
                    continue
                lines = inspect.getdoc(obj).split("\n")
                with self.subTest(name=f"{namespace.__name__}.{name}"):
                    self.assertTrue(lines[0].endswith("."), lines[0])
                    self.assertFalse("".join(lines[1:2]).strip(), lines[1:2])

    def test_description_is_docstring_first_line(self):
        for namespace in (synalinks.rewards, synalinks.metrics):
            for name, obj in vars(namespace).items():
                if not inspect.isclass(obj):
                    continue
                try:
                    instance = obj()
                except (TypeError, ValueError):
                    continue  # Needs constructor arguments (fn, language_model...).
                with self.subTest(name=f"{namespace.__name__}.{name}"):
                    first_line = inspect.getdoc(obj).split("\n")[0]
                    self.assertEqual(instance.description, first_line)

    def test_wrapped_function_gives_the_description(self):
        for wrapper in (
            synalinks.rewards.RewardFunctionWrapper,
            synalinks.rewards.BatchRewardFunctionWrapper,
            synalinks.metrics.MeanMetricWrapper,
        ):
            with self.subTest(wrapper=wrapper.__name__):
                self.assertEqual(wrapper(my_reward).description, "My own reward summary.")
        self.assertEqual(
            synalinks.rewards.ExactMatch().description,
            inspect.getdoc(synalinks.rewards.ExactMatch).split("\n")[0],
        )

    def test_program_as_judge_takes_the_program_description(self):
        program = AsyncMock()
        program.description = "Grades answers against the gold label."
        judge = synalinks.rewards.ProgramAsJudge(program=program)
        self.assertEqual(judge.description, "Grades answers against the gold label.")

    def test_description_argument_overrides_and_round_trips(self):
        for namespace in (synalinks.rewards, synalinks.metrics):
            for name, obj in vars(namespace).items():
                if not inspect.isclass(obj):
                    continue
                with self.subTest(name=f"{namespace.__name__}.{name}"):
                    self.assertIn("description", inspect.signature(obj).parameters)
                    try:
                        instance = obj(description="Custom.")
                    except (TypeError, ValueError):
                        continue  # Needs constructor arguments (fn, language_model...).
                    self.assertEqual(instance.description, "Custom.")
                    config = instance.get_config()
                    self.assertEqual(config["description"], "Custom.")
                    self.assertEqual(obj.from_config(config).description, "Custom.")

    def test_description_round_trips_for_classes_with_arguments(self):
        lm = synalinks.LanguageModel(model="ollama/mistral")
        rewards, metrics = synalinks.rewards, synalinks.metrics
        for build in (
            lambda **kw: rewards.LMAsJudge(language_model=lm, **kw),
            lambda **kw: rewards.AgentAsJudge(
                language_model=lm, tools=[synalinks.Tool(calculate)], **kw
            ),
            lambda **kw: rewards.RLMAsJudge(language_model=lm, **kw),
            lambda **kw: rewards.DeepAgentAsJudge(language_model=lm, **kw),
            lambda **kw: rewards.RubricsAsJudge(
                language_model=lm, rubrics=["bias"], **kw
            ),
            lambda **kw: rewards.Toxicity(language_model=lm, **kw),
            lambda **kw: rewards.ComposableReward(rewards=[rewards.ExactMatch()], **kw),
            lambda **kw: rewards.RewardFunctionWrapper(rewards.exact_match, **kw),
            lambda **kw: metrics.MeanMetricWrapper(rewards.exact_match, **kw),
            lambda **kw: metrics.PassAtK(reward=rewards.ExactMatch(), **kw),
        ):
            instance = build(description="Custom.")
            with self.subTest(name=type(instance).__name__):
                first_line = inspect.getdoc(type(instance)).split("\n")[0]
                if type(instance) not in (
                    rewards.RewardFunctionWrapper,
                    metrics.MeanMetricWrapper,
                ):
                    self.assertEqual(build().description, first_line)
                restored = type(instance).from_config(instance.get_config())
                self.assertEqual(restored.description, "Custom.")
