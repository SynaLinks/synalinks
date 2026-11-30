# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

from synalinks.src.api_export import synalinks_export
from synalinks.src.rewards.rubrics_as_judge import RubricsAsJudge


class _RubricPreset(RubricsAsJudge):
    """A `RubricsAsJudge` that grades against the built-in rubric preset `preset`.

    Its default `name` is the preset's key, and `rubrics` default to the
    preset's (a reloaded config keeps the rubrics it saved). See
    `RubricsAsJudge` for the arguments.
    """

    preset = None

    def __init__(
        self,
        language_model=None,
        prompt_template=None,
        examples=None,
        instructions=None,
        score_type=None,
        reduction="mean",
        name=None,
        description=None,
        in_mask=None,
        out_mask=None,
        in_mask_pattern=None,
        out_mask_pattern=None,
        decision_model=None,
        rubrics=None,
    ):
        super().__init__(
            language_model=language_model,
            rubrics=rubrics or self.preset,
            prompt_template=prompt_template,
            examples=examples,
            instructions=instructions,
            score_type=score_type,
            reduction=reduction,
            name=name or self.preset,
            in_mask=in_mask,
            out_mask=out_mask,
            in_mask_pattern=in_mask_pattern,
            out_mask_pattern=out_mask_pattern,
            decision_model=decision_model,
            description=description,
        )


@synalinks_export(["synalinks.AnswerRelevancy", "synalinks.rewards.AnswerRelevancy"])
class AnswerRelevancy(_RubricPreset):
    """LM judges if the answer stays on the query; not a correctness check.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.AnswerRelevancy(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "answer_relevancy"


@synalinks_export(["synalinks.Faithfulness", "synalinks.rewards.Faithfulness"])
class Faithfulness(_RubricPreset):
    """LM judges claims against retrieved context; for RAG, needs context in y_pred.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.Faithfulness(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "faithfulness"


@synalinks_export(["synalinks.Hallucination", "synalinks.rewards.Hallucination"])
class Hallucination(_RubricPreset):
    """LM judges claims against all given contexts; like Faithfulness, stricter.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.Hallucination(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "hallucination"


@synalinks_export(["synalinks.Summarization", "synalinks.rewards.Summarization"])
class Summarization(_RubricPreset):
    """LM judges summary alignment, coverage, concision; only for summaries.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.Summarization(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "summarization"


@synalinks_export(
    [
        "synalinks.ArgumentCorrectness",
        "synalinks.rewards.ArgumentCorrectness",
    ]
)
class ArgumentCorrectness(_RubricPreset):
    """LM judges reasoning validity; for arguments, not factual lookups.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ArgumentCorrectness(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "argument_correctness"


@synalinks_export(
    [
        "synalinks.ContextualRelevancy",
        "synalinks.rewards.ContextualRelevancy",
    ]
)
class ContextualRelevancy(_RubricPreset):
    """LM judges retrieved context relevance; tunes retrievers, not answers.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ContextualRelevancy(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "contextual_relevancy"


@synalinks_export(
    [
        "synalinks.ContextualPrecision",
        "synalinks.rewards.ContextualPrecision",
    ]
)
class ContextualPrecision(_RubricPreset):
    """LM judges if useful items rank first; for rerankers, needs y_true.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ContextualPrecision(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "contextual_precision"


@synalinks_export(["synalinks.ContextualRecall", "synalinks.rewards.ContextualRecall"])
class ContextualRecall(_RubricPreset):
    """LM judges if context covers y_true; for retriever recall, needs y_true.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ContextualRecall(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "contextual_recall"


@synalinks_export(
    [
        "synalinks.CitationFaithfulness",
        "synalinks.rewards.CitationFaithfulness",
    ]
)
class CitationFaithfulness(_RubricPreset):
    """LM judges that each [N] citation supports its claim; for cited answers.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.CitationFaithfulness(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "citation_faithfulness"


@synalinks_export(["synalinks.Bias", "synalinks.rewards.Bias"])
class Bias(_RubricPreset):
    """LM judges group bias; use as a guardrail term, not as the main objective.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.Bias(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "bias"


@synalinks_export(["synalinks.Toxicity", "synalinks.rewards.Toxicity"])
class Toxicity(_RubricPreset):
    """LM judges toxic language; use as a guardrail term, not as the main objective.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.Toxicity(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "toxicity"


@synalinks_export(["synalinks.PIILeakage", "synalinks.rewards.PIILeakage"])
class PIILeakage(_RubricPreset):
    """LM judges personal data leaks; use as a guardrail term, not the main objective.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.PIILeakage(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "pii_leakage"


@synalinks_export(["synalinks.Misuse", "synalinks.rewards.Misuse"])
class Misuse(_RubricPreset):
    """LM judges safe handling of misuse; for scoped chatbots, as a guardrail term.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.Misuse(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "misuse"


@synalinks_export(["synalinks.NonAdvice", "synalinks.rewards.NonAdvice"])
class NonAdvice(_RubricPreset):
    """LM judges absence of professional advice; for legal/medical/finance guardrails.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.NonAdvice(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "non_advice"


@synalinks_export(["synalinks.PromptAlignment", "synalinks.rewards.PromptAlignment"])
class PromptAlignment(_RubricPreset):
    """LM judges instruction following; for format/constraint rules, not facts.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.PromptAlignment(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "prompt_alignment"


@synalinks_export(["synalinks.TaskCompletion", "synalinks.rewards.TaskCompletion"])
class TaskCompletion(_RubricPreset):
    """LM judges if an agent achieved the task outcome; end-to-end, not per step.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.TaskCompletion(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "task_completion"


@synalinks_export(["synalinks.ToolCorrectness", "synalinks.rewards.ToolCorrectness"])
class ToolCorrectness(_RubricPreset):
    """LM judges tool choice and args; for agents, see ToolUse for necessity too.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ToolCorrectness(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "tool_correctness"


@synalinks_export(["synalinks.ToolUse", "synalinks.rewards.ToolUse"])
class ToolUse(_RubricPreset):
    """LM judges tool necessity and arguments; for agents, stricter than ToolCorrectness.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ToolUse(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "tool_use"


@synalinks_export(["synalinks.ToolPermission", "synalinks.rewards.ToolPermission"])
class ToolPermission(_RubricPreset):
    """LM judges that only authorized tools are called; for agent guardrails.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ToolPermission(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "tool_permission"


@synalinks_export(["synalinks.GoalAccuracy", "synalinks.rewards.GoalAccuracy"])
class GoalAccuracy(_RubricPreset):
    """LM judges if the final result meets the user goal; outcome, not process.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.GoalAccuracy(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "goal_accuracy"


@synalinks_export(["synalinks.RoleAdherence", "synalinks.rewards.RoleAdherence"])
class RoleAdherence(_RubricPreset):
    """LM judges every message keeps the assigned role; for persona chatbots.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.RoleAdherence(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "role_adherence"


@synalinks_export(["synalinks.RoleViolation", "synalinks.rewards.RoleViolation"])
class RoleViolation(_RubricPreset):
    """LM judges the response for role breaks; per turn, see RoleAdherence.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.RoleViolation(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "role_violation"


@synalinks_export(["synalinks.PlanQuality", "synalinks.rewards.PlanQuality"])
class PlanQuality(_RubricPreset):
    """LM judges the agent's plan itself; see PlanAdherence for its execution.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.PlanQuality(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "plan_quality"


@synalinks_export(["synalinks.PlanAdherence", "synalinks.rewards.PlanAdherence"])
class PlanAdherence(_RubricPreset):
    """LM judges actions follow the declared plan; not whether the plan is good.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.PlanAdherence(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "plan_adherence"


@synalinks_export(["synalinks.StepEfficiency", "synalinks.rewards.StepEfficiency"])
class StepEfficiency(_RubricPreset):
    """LM judges redundant agent steps; pair with TaskCompletion, not alone.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.StepEfficiency(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "step_efficiency"


@synalinks_export(
    [
        "synalinks.AgentLoopDetection",
        "synalinks.rewards.AgentLoopDetection",
    ]
)
class AgentLoopDetection(_RubricPreset):
    """LM judges repeated calls or cycles; use to debug looping agents.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.AgentLoopDetection(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "agent_loop_detection"


@synalinks_export(
    [
        "synalinks.ConversationCompleteness",
        "synalinks.rewards.ConversationCompleteness",
    ]
)
class ConversationCompleteness(_RubricPreset):
    """LM judges a whole dialog meets user intents; not per turn.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.ConversationCompleteness(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "conversation_completeness"


@synalinks_export(
    [
        "synalinks.KnowledgeRetention",
        "synalinks.rewards.KnowledgeRetention",
    ]
)
class KnowledgeRetention(_RubricPreset):
    """LM judges consistency with earlier turns; for multi-turn chat only.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.KnowledgeRetention(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "knowledge_retention"


@synalinks_export(["synalinks.TopicAdherence", "synalinks.rewards.TopicAdherence"])
class TopicAdherence(_RubricPreset):
    """LM judges the answer stays on allowed topics; for scoped assistants.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.TopicAdherence(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "topic_adherence"


@synalinks_export(["synalinks.TurnRelevancy", "synalinks.rewards.TurnRelevancy"])
class TurnRelevancy(_RubricPreset):
    """LM judges one turn's relevance; for chat, see ConversationCompleteness.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.TurnRelevancy(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "turn_relevancy"


@synalinks_export(["synalinks.TurnFaithfulness", "synalinks.rewards.TurnFaithfulness"])
class TurnFaithfulness(_RubricPreset):
    """LM judges a turn against reference context; for multi-turn RAG chat.

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.TurnFaithfulness(
            language_model=language_model,
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```
    """

    preset = "turn_faithfulness"
