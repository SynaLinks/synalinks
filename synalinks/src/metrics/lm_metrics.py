# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

"""Operational metrics for `LanguageModel` runtime counters.

All metrics in this file read counters that the LM populates on each
provider call. Routing across `inference`, `reward`, and `optimizer`
phases follows the active `op_scope` (a contextvar the trainer sets via
`synalinks.src.backend.common.op_scope.op_scope`).

A `DecisionModel` keeps the same counters, so these metrics count its calls
too. The models reachable from the program are collected on `compile()`,
including `fallback` chains and the models of the compiled reward (e.g. a
judge's), whose calls run during the reward phase.

Every attempt's tokens, cost and latency are counted, retries included, so
the "per call" averages divide by the calls that ended (`calls`, the
successes, plus `failed_calls`).

Class hierarchy:

    LMOperationalMetric         (base, _phase = "inference")
    ├── LMRewardsOperationalMetric     (_phase = "reward")
    └── LMOptimizersOperationalMetric  (_phase = "optimizer")
"""

from synalinks.src.api_export import synalinks_export
from synalinks.src.metrics.metrics_utils import ModelOperationalMetric
from synalinks.src.metrics.metrics_utils import language_models

_TRACKED_SUFFIXES = (
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "tokens",
    "elapsed_s",
    "cost",
    "cached_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
    "failed_calls",
    "fallback_activations",
    "streaming_calls",
    "streaming_ttft_s",
    "streaming_ttlt_s",
    "trajectory_calls",
    "trajectory_ttft_s",
)


# ---------------------------------------------------------------------------
# Inference-phase base + metrics
# ---------------------------------------------------------------------------


@synalinks_export(
    [
        "synalinks.metrics.LMOperationalMetric",
        "synalinks.LMOperationalMetric",
    ]
)
class LMOperationalMetric(ModelOperationalMetric):
    """LM counter metric base; subclass to add one, don't compile it directly.

    Subclasses set `_phase` to one of ``"inference"``, ``"reward"``, or
    ``"optimizer"`` to read from the corresponding counter set on each
    bound LM. Counters are populated by the LM based on the active
    ``op_scope`` (contextvar) the trainer sets for each phase.

    The metric binds itself automatically to every `LanguageModel`
    reachable from the program (and their `.fallback` chains) when
    `program.compile()` is called, and counters are summed across all.

    Example (with a concrete subclass):

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.InputTokens(),
        ],
    )
    ```
    """

    _collect = staticmethod(language_models)
    _tracked_suffixes = _TRACKED_SUFFIXES

    @property
    def language_models(self):
        return list(self._models)


@synalinks_export("synalinks.metrics.InputTokens")
class InputTokens(LMOperationalMetric):
    """Prompt tokens; use to track prompt size, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.InputTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="input_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("prompt_tokens"))


@synalinks_export("synalinks.metrics.OutputTokens")
class OutputTokens(LMOperationalMetric):
    """Completion tokens; use to track output length, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OutputTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="output_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("completion_tokens"))


@synalinks_export("synalinks.metrics.TotalTokens")
class TotalTokens(LMOperationalMetric):
    """Total tokens; use to track token usage, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.TotalTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="total_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("tokens"))


@synalinks_export("synalinks.metrics.AvgInputTokensPerCall")
class AvgInputTokensPerCall(LMOperationalMetric):
    """Prompt tokens per call; use to spot prompt bloat, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgInputTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_input_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("prompt_tokens") / calls


@synalinks_export("synalinks.metrics.AvgOutputTokensPerCall")
class AvgOutputTokensPerCall(LMOperationalMetric):
    """Output tokens per call; use to spot verbosity, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOutputTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_output_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("completion_tokens") / calls


@synalinks_export("synalinks.metrics.AvgTotalTokensPerCall")
class AvgTotalTokensPerCall(LMOperationalMetric):
    """Tokens per call; use to compare prompts, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgTotalTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_total_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("tokens") / calls


@synalinks_export("synalinks.metrics.AvgCachedTokensPerCall")
class AvgCachedTokensPerCall(LMOperationalMetric):
    """Cached tokens per call; use to check caching, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgCachedTokensPerCall(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="avg_cached_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cached_tokens") / calls


@synalinks_export("synalinks.metrics.AvgCacheCreationTokensPerCall")
class AvgCacheCreationTokensPerCall(LMOperationalMetric):
    """Cache-write tokens per call; use to check cache cost, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgCacheCreationTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_cache_creation_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cache_creation_tokens") / calls


@synalinks_export("synalinks.metrics.AvgReasoningTokensPerCall")
class AvgReasoningTokensPerCall(LMOperationalMetric):
    """Reasoning tokens per call; use to tune thinking, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgReasoningTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reasoning_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("reasoning_tokens") / calls


@synalinks_export("synalinks.metrics.TokensPerSecond")
class TokensPerSecond(LMOperationalMetric):
    """Total tokens per second; use to measure LM speed, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.TokensPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="tokens_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("tokens") / wall


@synalinks_export("synalinks.metrics.Throughput")
class Throughput(LMOperationalMetric):
    """Output tokens per second; use to measure LM speed, not to judge quality.

    Divides by the phase's wall-clock span, so it reflects concurrency.
    See `TokensPerSecond` for input + output tokens.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.Throughput(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="throughput", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("completion_tokens") / wall


@synalinks_export("synalinks.metrics.AvgLatency")
class AvgLatency(LMOperationalMetric):
    """Seconds per LM call; use to measure latency, not to judge quality.

    Computed as ``elapsed_s / (calls + failed_calls)``. Because ``elapsed_s``
    accumulates each call's own duration, this reports the mean per-call
    latency regardless of how many calls ran concurrently -- unlike
    `Throughput`, which divides output tokens by the phase's wall-clock span
    and so does reflect concurrency.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgLatency(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_latency", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("elapsed_s") / calls


@synalinks_export("synalinks.metrics.Cost")
class Cost(LMOperationalMetric):
    """Provider cost (USD); use to budget spend, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.Cost(),
        ],
    )
    ```
    """

    def __init__(self, name="cost", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return float(self._delta("cost"))


@synalinks_export("synalinks.metrics.AvgCostPerCall")
class AvgCostPerCall(LMOperationalMetric):
    """USD per LM call; use to compare models, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgCostPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_cost_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cost") / calls


@synalinks_export("synalinks.metrics.CachedTokens")
class CachedTokens(LMOperationalMetric):
    """Cached prompt tokens; use to check caching, not to judge quality.

    For Anthropic this is reported as `cache_read_input_tokens`; for OpenAI
    as `cached_tokens`. LiteLLM normalizes both into
    `usage.prompt_tokens_details.cached_tokens`.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.CachedTokens(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="cached_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cached_tokens"))


@synalinks_export("synalinks.metrics.CacheCreationTokens")
class CacheCreationTokens(LMOperationalMetric):
    """Prompt cache write tokens; use to check cache cost, not to judge quality.

    Tokens written to the prompt cache during this run (Anthropic
    `cache_creation_input_tokens`; you pay a higher rate for these).

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.CacheCreationTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="cache_creation_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cache_creation_tokens"))


@synalinks_export("synalinks.metrics.CacheHitRate")
class CacheHitRate(LMOperationalMetric):
    """Prompt cache hit rate; use to tune caching, not to judge quality.

    A high value here is one of the biggest cost levers; aim for 0.7+
    on a production workload with stable system prompts.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.CacheHitRate(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="cache_hit_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        prompt = self._delta("prompt_tokens")
        if prompt <= 0:
            return 0.0
        return self._delta("cached_tokens") / prompt


@synalinks_export("synalinks.metrics.ReasoningTokens")
class ReasoningTokens(LMOperationalMetric):
    """Reasoning tokens; use to track thinking cost, not to judge quality.

    Reasoning/thinking tokens produced during this run (Claude
    extended thinking, OpenAI o-series). Not included in the visible
    completion content but billed as output tokens.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.ReasoningTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="reasoning_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("reasoning_tokens"))


@synalinks_export("synalinks.metrics.ReasoningTokenShare")
class ReasoningTokenShare(LMOperationalMetric):
    """Reasoning share of output tokens; use to check a model thinks, not quality.

    Fraction of completion tokens spent on reasoning:
    reasoning_tokens / completion_tokens. Signals whether a thinking
    model is actually thinking on the workload.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.ReasoningTokenShare(),
        ],
    )
    ```
    """

    def __init__(self, name="reasoning_token_share", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        completion = self._delta("completion_tokens")
        if completion <= 0:
            return 0.0
        return self._delta("reasoning_tokens") / completion


@synalinks_export("synalinks.metrics.FailedCalls")
class FailedCalls(LMOperationalMetric):
    """Failed LM calls; use to watch reliability, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.FailedCalls(),
        ],
    )
    ```
    """

    def __init__(self, name="failed_calls", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("failed_calls"))


@synalinks_export("synalinks.metrics.FallbackActivations")
class FallbackActivations(LMOperationalMetric):
    """Fallback chain activations; use to watch providers, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.FallbackActivations(),
        ],
    )
    ```
    """

    def __init__(self, name="fallback_activations", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("fallback_activations"))


@synalinks_export("synalinks.metrics.ErrorRate")
class ErrorRate(LMOperationalMetric):
    """LM error rate; use to watch reliability, not to judge quality.

    The headline reliability signal: successful calls bump `calls`, failures
    bump `failed_calls`.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.ErrorRate(),
        ],
    )
    ```
    """

    def __init__(self, name="error_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        failed = self._delta("failed_calls")
        total = self._delta("calls") + failed
        if total <= 0:
            return 0.0
        return failed / total


@synalinks_export("synalinks.metrics.AvgTimeToFirstToken")
class AvgTimeToFirstToken(LMOperationalMetric):
    """Mean time to first token of streamed calls; for UX latency, 0 unstreamed.

    Measured per streamed call as the wall-clock from the provider request
    start to the first non-empty chunk (content or reasoning), then averaged
    over the streamed calls in this run. The headline interactivity signal:
    how long a user waits before output begins appearing. Only `streaming=True`
    calls contribute -- which the generator restricts to inference -- so this
    reads 0.0 on runs that never stream.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgTimeToFirstToken(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_time_to_first_token", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("streaming_calls")
        if calls <= 0:
            return 0.0
        return self._delta("streaming_ttft_s") / calls


@synalinks_export("synalinks.metrics.AvgTimeToLastToken")
class AvgTimeToLastToken(LMOperationalMetric):
    """Mean time to last token of streamed calls; for UX latency, 0 unstreamed.

    Measured per streamed call as the wall-clock from the provider request
    start to the final non-empty chunk, then averaged over the streamed calls
    in this run -- i.e. the mean end-to-end duration of a streamed response.
    Always greater than or equal to `AvgTimeToFirstToken`; the gap between the
    two is the generation span. Only `streaming=True` calls contribute, so this
    reads 0.0 on runs that never stream.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgTimeToLastToken(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_time_to_last_token", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("streaming_calls")
        if calls <= 0:
            return 0.0
        return self._delta("streaming_ttlt_s") / calls


@synalinks_export("synalinks.metrics.AvgTrajectoryTimeToFirstToken")
class AvgTrajectoryTimeToFirstToken(LMOperationalMetric):
    """Mean agent time to first answer token; streamed agents only.

    Like `AvgTimeToFirstToken`, but the clock starts at the outermost agent's
    trajectory start rather than at the final LM request -- so it includes every
    tool-calling round before the final answer, capturing the user-perceived
    "how long until the agent starts answering". Measured per streamed call that
    runs inside an agent `trajectory_scope`, then averaged over those calls.

    Only streamed final answers produced inside an agent contribute, so this
    reads 0.0 for runs without a streaming agent. For a streamed call with no
    tool-calling rounds it coincides with `AvgTimeToFirstToken`.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgTrajectoryTimeToFirstToken(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_trajectory_time_to_first_token", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("trajectory_calls")
        if calls <= 0:
            return 0.0
        return self._delta("trajectory_ttft_s") / calls


# ---------------------------------------------------------------------------
# Reward-phase metrics
# ---------------------------------------------------------------------------


@synalinks_export(
    [
        "synalinks.metrics.LMRewardsOperationalMetric",
        "synalinks.LMRewardsOperationalMetric",
    ]
)
class LMRewardsOperationalMetric(LMOperationalMetric):
    """Reward-phase LM counter base; subclass to add one, don't compile it.

    Reads from each bound LM's `reward_cumulated_*` counters, which the
    LM populates while `Trainer.compute_reward` is running.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.LMRewardsOperationalMetric(),
        ],
    )
    ```
    """

    _phase = "reward"


@synalinks_export("synalinks.metrics.RewardInputTokens")
class RewardInputTokens(LMRewardsOperationalMetric):
    """Reward-phase prompt tokens; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardInputTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_input_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("prompt_tokens"))


@synalinks_export("synalinks.metrics.RewardOutputTokens")
class RewardOutputTokens(LMRewardsOperationalMetric):
    """Reward-phase completion tokens; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardOutputTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_output_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("completion_tokens"))


@synalinks_export("synalinks.metrics.RewardTotalTokens")
class RewardTotalTokens(LMRewardsOperationalMetric):
    """Reward-phase total tokens; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardTotalTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_total_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("tokens"))


@synalinks_export("synalinks.metrics.AvgRewardInputTokensPerCall")
class AvgRewardInputTokensPerCall(LMRewardsOperationalMetric):
    """Reward-phase prompt tokens per call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardInputTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_input_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("prompt_tokens") / calls


@synalinks_export("synalinks.metrics.AvgRewardOutputTokensPerCall")
class AvgRewardOutputTokensPerCall(LMRewardsOperationalMetric):
    """Reward-phase output tokens per call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardOutputTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_output_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("completion_tokens") / calls


@synalinks_export("synalinks.metrics.AvgRewardTotalTokensPerCall")
class AvgRewardTotalTokensPerCall(LMRewardsOperationalMetric):
    """Reward-phase tokens per call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardTotalTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_total_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("tokens") / calls


@synalinks_export("synalinks.metrics.AvgRewardCachedTokensPerCall")
class AvgRewardCachedTokensPerCall(LMRewardsOperationalMetric):
    """Reward-phase cached tokens per call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardCachedTokensPerCall(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="avg_reward_cached_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cached_tokens") / calls


@synalinks_export("synalinks.metrics.AvgRewardCacheCreationTokensPerCall")
class AvgRewardCacheCreationTokensPerCall(LMRewardsOperationalMetric):
    """Reward-phase cache-write tokens per call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardCacheCreationTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(
        self, name="avg_reward_cache_creation_tokens_per_call", description=None
    ):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cache_creation_tokens") / calls


@synalinks_export("synalinks.metrics.AvgRewardReasoningTokensPerCall")
class AvgRewardReasoningTokensPerCall(LMRewardsOperationalMetric):
    """Reward-phase reasoning tokens per call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardReasoningTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_reasoning_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("reasoning_tokens") / calls


@synalinks_export("synalinks.metrics.RewardTokensPerSecond")
class RewardTokensPerSecond(LMRewardsOperationalMetric):
    """Reward-phase total tokens per second; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardTokensPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_tokens_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("tokens") / wall


@synalinks_export("synalinks.metrics.RewardThroughput")
class RewardThroughput(LMRewardsOperationalMetric):
    """Reward-phase output tokens per second; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardThroughput(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_throughput", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("completion_tokens") / wall


@synalinks_export("synalinks.metrics.AvgRewardLatency")
class AvgRewardLatency(LMRewardsOperationalMetric):
    """Reward-phase seconds per LM call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardLatency(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_latency", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("elapsed_s") / calls


@synalinks_export("synalinks.metrics.RewardCost")
class RewardCost(LMRewardsOperationalMetric):
    """Reward-phase provider cost (USD); judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardCost(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_cost", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return float(self._delta("cost"))


@synalinks_export("synalinks.metrics.AvgRewardCostPerCall")
class AvgRewardCostPerCall(LMRewardsOperationalMetric):
    """Reward-phase uSD per LM call; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardCostPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_cost_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cost") / calls


@synalinks_export("synalinks.metrics.RewardCachedTokens")
class RewardCachedTokens(LMRewardsOperationalMetric):
    """Reward-phase cached prompt tokens; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardCachedTokens(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_cached_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cached_tokens"))


@synalinks_export("synalinks.metrics.RewardCacheCreationTokens")
class RewardCacheCreationTokens(LMRewardsOperationalMetric):
    """Reward-phase prompt cache write tokens; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardCacheCreationTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_cache_creation_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cache_creation_tokens"))


@synalinks_export("synalinks.metrics.RewardCacheHitRate")
class RewardCacheHitRate(LMRewardsOperationalMetric):
    """Reward-phase prompt cache hit rate; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardCacheHitRate(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_cache_hit_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        prompt = self._delta("prompt_tokens")
        if prompt <= 0:
            return 0.0
        return self._delta("cached_tokens") / prompt


@synalinks_export("synalinks.metrics.RewardReasoningTokens")
class RewardReasoningTokens(LMRewardsOperationalMetric):
    """Reward-phase reasoning tokens; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardReasoningTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_reasoning_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("reasoning_tokens"))


@synalinks_export("synalinks.metrics.RewardReasoningTokenShare")
class RewardReasoningTokenShare(LMRewardsOperationalMetric):
    """Reward-phase reasoning share of output; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardReasoningTokenShare(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_reasoning_token_share", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        completion = self._delta("completion_tokens")
        if completion <= 0:
            return 0.0
        return self._delta("reasoning_tokens") / completion


@synalinks_export("synalinks.metrics.RewardFailedCalls")
class RewardFailedCalls(LMRewardsOperationalMetric):
    """Reward-phase failed LM calls; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardFailedCalls(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_failed_calls", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("failed_calls"))


@synalinks_export("synalinks.metrics.RewardFallbackActivations")
class RewardFallbackActivations(LMRewardsOperationalMetric):
    """Reward-phase fallback chain activations; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardFallbackActivations(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_fallback_activations", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("fallback_activations"))


@synalinks_export("synalinks.metrics.RewardErrorRate")
class RewardErrorRate(LMRewardsOperationalMetric):
    """Reward-phase lM error rate; judge overhead, 0 without LM judges.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardErrorRate(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_error_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        failed = self._delta("failed_calls")
        total = self._delta("calls") + failed
        if total <= 0:
            return 0.0
        return failed / total


# ---------------------------------------------------------------------------
# Optimizer-phase metrics
# ---------------------------------------------------------------------------


@synalinks_export(
    [
        "synalinks.metrics.LMOptimizersOperationalMetric",
        "synalinks.LMOptimizersOperationalMetric",
    ]
)
class LMOptimizersOperationalMetric(LMOperationalMetric):
    """Optimizer-phase LM counter base; subclass to add one, don't compile it.

    Reads from each bound LM's `optimizer_cumulated_*` counters, which
    the LM populates while `Optimizer.optimize` is running (but not
    while nested reward computation is in progress; those go to the
    rewards bucket).

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.LMOptimizersOperationalMetric(),
        ],
    )
    ```
    """

    _phase = "optimizer"


@synalinks_export("synalinks.metrics.OptimizerInputTokens")
class OptimizerInputTokens(LMOptimizersOperationalMetric):
    """Optimizer-phase prompt tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerInputTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_input_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("prompt_tokens"))


@synalinks_export("synalinks.metrics.OptimizerOutputTokens")
class OptimizerOutputTokens(LMOptimizersOperationalMetric):
    """Optimizer-phase completion tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerOutputTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_output_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("completion_tokens"))


@synalinks_export("synalinks.metrics.OptimizerTotalTokens")
class OptimizerTotalTokens(LMOptimizersOperationalMetric):
    """Optimizer-phase total tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerTotalTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_total_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("tokens"))


@synalinks_export("synalinks.metrics.AvgOptimizerInputTokensPerCall")
class AvgOptimizerInputTokensPerCall(LMOptimizersOperationalMetric):
    """Optimizer-phase prompt tokens per call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerInputTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_input_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("prompt_tokens") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerOutputTokensPerCall")
class AvgOptimizerOutputTokensPerCall(LMOptimizersOperationalMetric):
    """Optimizer-phase output tokens per call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerOutputTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_output_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("completion_tokens") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerTotalTokensPerCall")
class AvgOptimizerTotalTokensPerCall(LMOptimizersOperationalMetric):
    """Optimizer-phase tokens per call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerTotalTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_total_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("tokens") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerCachedTokensPerCall")
class AvgOptimizerCachedTokensPerCall(LMOptimizersOperationalMetric):
    """Optimizer-phase cached tokens per call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerCachedTokensPerCall(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="avg_optimizer_cached_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cached_tokens") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerCacheCreationTokensPerCall")
class AvgOptimizerCacheCreationTokensPerCall(LMOptimizersOperationalMetric):
    """Optimizer-phase cache writes per call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerCacheCreationTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(
        self, name="avg_optimizer_cache_creation_tokens_per_call", description=None
    ):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cache_creation_tokens") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerReasoningTokensPerCall")
class AvgOptimizerReasoningTokensPerCall(LMOptimizersOperationalMetric):
    """Optimizer-phase reasoning tokens per call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerReasoningTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_reasoning_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("reasoning_tokens") / calls


@synalinks_export("synalinks.metrics.OptimizerTokensPerSecond")
class OptimizerTokensPerSecond(LMOptimizersOperationalMetric):
    """Optimizer-phase total tokens per second; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerTokensPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_tokens_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("tokens") / wall


@synalinks_export("synalinks.metrics.OptimizerThroughput")
class OptimizerThroughput(LMOptimizersOperationalMetric):
    """Optimizer-phase output tokens per second; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerThroughput(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_throughput", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("completion_tokens") / wall


@synalinks_export("synalinks.metrics.AvgOptimizerLatency")
class AvgOptimizerLatency(LMOptimizersOperationalMetric):
    """Optimizer-phase seconds per LM call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerLatency(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_latency", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("elapsed_s") / calls


@synalinks_export("synalinks.metrics.OptimizerCost")
class OptimizerCost(LMOptimizersOperationalMetric):
    """Optimizer-phase provider cost (USD); optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerCost(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_cost", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return float(self._delta("cost"))


@synalinks_export("synalinks.metrics.AvgOptimizerCostPerCall")
class AvgOptimizerCostPerCall(LMOptimizersOperationalMetric):
    """Optimizer-phase uSD per LM call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerCostPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_cost_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls") + self._delta("failed_calls")
        if calls <= 0:
            return 0.0
        return self._delta("cost") / calls


@synalinks_export("synalinks.metrics.OptimizerCachedTokens")
class OptimizerCachedTokens(LMOptimizersOperationalMetric):
    """Optimizer-phase cached prompt tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerCachedTokens(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_cached_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cached_tokens"))


@synalinks_export("synalinks.metrics.OptimizerCacheCreationTokens")
class OptimizerCacheCreationTokens(LMOptimizersOperationalMetric):
    """Optimizer-phase prompt cache write tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerCacheCreationTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_cache_creation_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cache_creation_tokens"))


@synalinks_export("synalinks.metrics.OptimizerCacheHitRate")
class OptimizerCacheHitRate(LMOptimizersOperationalMetric):
    """Optimizer-phase prompt cache hit rate; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerCacheHitRate(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_cache_hit_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        prompt = self._delta("prompt_tokens")
        if prompt <= 0:
            return 0.0
        return self._delta("cached_tokens") / prompt


@synalinks_export("synalinks.metrics.OptimizerReasoningTokens")
class OptimizerReasoningTokens(LMOptimizersOperationalMetric):
    """Optimizer-phase reasoning tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerReasoningTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_reasoning_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("reasoning_tokens"))


@synalinks_export("synalinks.metrics.OptimizerReasoningTokenShare")
class OptimizerReasoningTokenShare(LMOptimizersOperationalMetric):
    """Optimizer-phase reasoning share of output; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerReasoningTokenShare(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_reasoning_token_share", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        completion = self._delta("completion_tokens")
        if completion <= 0:
            return 0.0
        return self._delta("reasoning_tokens") / completion


@synalinks_export("synalinks.metrics.OptimizerFailedCalls")
class OptimizerFailedCalls(LMOptimizersOperationalMetric):
    """Optimizer-phase failed LM calls; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerFailedCalls(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_failed_calls", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("failed_calls"))


@synalinks_export("synalinks.metrics.OptimizerFallbackActivations")
class OptimizerFallbackActivations(LMOptimizersOperationalMetric):
    """Optimizer-phase fallback chain activations; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerFallbackActivations(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_fallback_activations", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("fallback_activations"))


@synalinks_export("synalinks.metrics.OptimizerErrorRate")
class OptimizerErrorRate(LMOptimizersOperationalMetric):
    """Optimizer-phase lM error rate; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerErrorRate(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_error_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        failed = self._delta("failed_calls")
        total = self._delta("calls") + failed
        if total <= 0:
            return 0.0
        return failed / total
