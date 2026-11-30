# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

"""Operational metrics for `EmbeddingModel` runtime counters.

All metrics read counters that the EM populates on each provider call.
Routing across `inference`, `reward`, and `optimizer` phases follows the
active `op_scope` (a contextvar the trainer sets per phase).

Class hierarchy:

    EmbeddingModelOperationalMetric                  (base, "inference")
    ├── EmbeddingModelRewardsOperationalMetric             ("reward")
    └── EmbeddingModelOptimizersOperationalMetric          ("optimizer")
"""

from synalinks.src.api_export import synalinks_export
from synalinks.src.metrics.metrics_utils import ModelOperationalMetric
from synalinks.src.metrics.metrics_utils import embedding_models

_TRACKED_SUFFIXES = (
    "calls",
    "prompt_tokens",
    "tokens",
    "vectors",
    "elapsed_s",
    "cost",
    "cached_tokens",
    "failed_calls",
    "fallback_activations",
)


# ---------------------------------------------------------------------------
# Inference-phase base + metrics
# ---------------------------------------------------------------------------


@synalinks_export(
    [
        "synalinks.metrics.EmbeddingModelOperationalMetric",
        "synalinks.EmbeddingModelOperationalMetric",
    ]
)
class EmbeddingModelOperationalMetric(ModelOperationalMetric):
    """Embedding counter metric base; subclass to add one, don't compile it.

    Subclasses set `_phase` to one of ``"inference"``, ``"reward"``, or
    ``"optimizer"`` to read the corresponding counter set on each bound
    embedding model. Counters are populated by the EM based on the active
    ``op_scope`` (contextvar) the trainer sets for each phase.

    Binds itself automatically to every `EmbeddingModel` reachable from
    the program (and their `.fallback` chains) on `program.compile()`.

    Example (with a concrete subclass):

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingTokens(),
        ],
    )
    ```
    """

    _collect = staticmethod(embedding_models)
    _tracked_suffixes = _TRACKED_SUFFIXES

    @property
    def embedding_models(self):
        return list(self._models)


@synalinks_export("synalinks.metrics.EmbeddingTokens")
class EmbeddingTokens(EmbeddingModelOperationalMetric):
    """Embedded tokens; use to track embedding usage, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="embedding_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("tokens"))


@synalinks_export("synalinks.metrics.EmbeddingVectors")
class EmbeddingVectors(EmbeddingModelOperationalMetric):
    """Vectors produced; use to track embedding volume, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingVectors(),
        ],
    )
    ```
    """

    def __init__(self, name="embedding_vectors", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("vectors"))


@synalinks_export("synalinks.metrics.EmbeddingCost")
class EmbeddingCost(EmbeddingModelOperationalMetric):
    """Embedding cost (USD); use to budget spend, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingCost(),
        ],
    )
    ```
    """

    def __init__(self, name="embedding_cost", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return float(self._delta("cost"))


@synalinks_export("synalinks.metrics.EmbeddingThroughput")
class EmbeddingThroughput(EmbeddingModelOperationalMetric):
    """Embedding calls per second; use to measure EM speed, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingThroughput(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="embedding_throughput", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("calls") / wall


@synalinks_export("synalinks.metrics.AvgEmbeddingLatency")
class AvgEmbeddingLatency(EmbeddingModelOperationalMetric):
    """Seconds per EM call; use to measure latency, not to judge quality.

    Computed as ``elapsed_s / calls``. Because ``elapsed_s`` accumulates each
    call's own duration, this reports the mean per-call latency regardless of
    concurrency -- unlike `EmbeddingThroughput`, which divides by the phase's
    wall-clock span. The two coincide (latency = 1 / throughput) only when
    calls run serially.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgEmbeddingLatency(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_embedding_latency", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("elapsed_s") / calls


@synalinks_export("synalinks.metrics.EmbeddingTokensPerSecond")
class EmbeddingTokensPerSecond(EmbeddingModelOperationalMetric):
    """Embedded tokens per second; use to measure EM speed, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingTokensPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="embedding_tokens_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("tokens") / wall


@synalinks_export("synalinks.metrics.EmbeddingVectorsPerSecond")
class EmbeddingVectorsPerSecond(EmbeddingModelOperationalMetric):
    """Vectors per second; use to measure EM speed, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingVectorsPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="embedding_vectors_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("vectors") / wall


@synalinks_export("synalinks.metrics.AvgEmbeddingTokensPerCall")
class AvgEmbeddingTokensPerCall(EmbeddingModelOperationalMetric):
    """Tokens per EM call; use to check batching, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgEmbeddingTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_embedding_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("tokens") / calls


@synalinks_export("synalinks.metrics.AvgEmbeddingVectorsPerCall")
class AvgEmbeddingVectorsPerCall(EmbeddingModelOperationalMetric):
    """Vectors per EM call; use to check batching, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgEmbeddingVectorsPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_embedding_vectors_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("vectors") / calls


@synalinks_export("synalinks.metrics.AvgEmbeddingCostPerCall")
class AvgEmbeddingCostPerCall(EmbeddingModelOperationalMetric):
    """USD per EM call; use to compare models, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgEmbeddingCostPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_embedding_cost_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("cost") / calls


@synalinks_export("synalinks.metrics.AvgEmbeddingCachedTokensPerCall")
class AvgEmbeddingCachedTokensPerCall(EmbeddingModelOperationalMetric):
    """Cached tokens per EM call; use to check caching, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgEmbeddingCachedTokensPerCall(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="avg_embedding_cached_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("cached_tokens") / calls


@synalinks_export("synalinks.metrics.EmbeddingCachedTokens")
class EmbeddingCachedTokens(EmbeddingModelOperationalMetric):
    """Cached embedding tokens; use to check caching, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingCachedTokens(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="embedding_cached_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cached_tokens"))


@synalinks_export("synalinks.metrics.EmbeddingCacheHitRate")
class EmbeddingCacheHitRate(EmbeddingModelOperationalMetric):
    """Embedding cache hit rate; use to tune caching, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingCacheHitRate(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="embedding_cache_hit_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        prompt = self._delta("prompt_tokens")
        if prompt <= 0:
            return 0.0
        return self._delta("cached_tokens") / prompt


@synalinks_export("synalinks.metrics.EmbeddingFailedCalls")
class EmbeddingFailedCalls(EmbeddingModelOperationalMetric):
    """Failed embedding calls; use to watch reliability, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingFailedCalls(),
        ],
    )
    ```
    """

    def __init__(self, name="embedding_failed_calls", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("failed_calls"))


@synalinks_export("synalinks.metrics.EmbeddingFallbackActivations")
class EmbeddingFallbackActivations(EmbeddingModelOperationalMetric):
    """Embedding fallbacks; use to watch providers, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingFallbackActivations(),
        ],
    )
    ```
    """

    def __init__(self, name="embedding_fallback_activations", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("fallback_activations"))


@synalinks_export("synalinks.metrics.EmbeddingErrorRate")
class EmbeddingErrorRate(EmbeddingModelOperationalMetric):
    """Embedding error rate; use to watch reliability, not to judge quality.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingErrorRate(),
        ],
    )
    ```
    """

    def __init__(self, name="embedding_error_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        failed = self._delta("failed_calls")
        total = self._delta("calls") + failed
        if total <= 0:
            return 0.0
        return failed / total


# ---------------------------------------------------------------------------
# Reward-phase metrics
# ---------------------------------------------------------------------------


@synalinks_export(
    [
        "synalinks.metrics.EmbeddingModelRewardsOperationalMetric",
        "synalinks.EmbeddingModelRewardsOperationalMetric",
    ]
)
class EmbeddingModelRewardsOperationalMetric(EmbeddingModelOperationalMetric):
    """Reward-phase embedding counter base; subclass it, don't compile it.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingModelRewardsOperationalMetric(),
        ],
    )
    ```
    """

    _phase = "reward"


@synalinks_export("synalinks.metrics.RewardEmbeddingTokens")
class RewardEmbeddingTokens(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase embedded tokens; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_embedding_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("tokens"))


@synalinks_export("synalinks.metrics.RewardEmbeddingVectors")
class RewardEmbeddingVectors(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase vectors produced; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingVectors(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_embedding_vectors", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("vectors"))


@synalinks_export("synalinks.metrics.RewardEmbeddingCost")
class RewardEmbeddingCost(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase embedding cost (USD); judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingCost(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_embedding_cost", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return float(self._delta("cost"))


@synalinks_export("synalinks.metrics.RewardEmbeddingThroughput")
class RewardEmbeddingThroughput(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase embedding calls per second; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingThroughput(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_embedding_throughput", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("calls") / wall


@synalinks_export("synalinks.metrics.AvgRewardEmbeddingLatency")
class AvgRewardEmbeddingLatency(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase seconds per EM call; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardEmbeddingLatency(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_embedding_latency", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("elapsed_s") / calls


@synalinks_export("synalinks.metrics.RewardEmbeddingTokensPerSecond")
class RewardEmbeddingTokensPerSecond(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase embedded tokens per second; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingTokensPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_embedding_tokens_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("tokens") / wall


@synalinks_export("synalinks.metrics.RewardEmbeddingVectorsPerSecond")
class RewardEmbeddingVectorsPerSecond(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase vectors per second; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingVectorsPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_embedding_vectors_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("vectors") / wall


@synalinks_export("synalinks.metrics.AvgRewardEmbeddingTokensPerCall")
class AvgRewardEmbeddingTokensPerCall(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase tokens per EM call; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardEmbeddingTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_embedding_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("tokens") / calls


@synalinks_export("synalinks.metrics.AvgRewardEmbeddingVectorsPerCall")
class AvgRewardEmbeddingVectorsPerCall(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase vectors per EM call; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardEmbeddingVectorsPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_embedding_vectors_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("vectors") / calls


@synalinks_export("synalinks.metrics.AvgRewardEmbeddingCostPerCall")
class AvgRewardEmbeddingCostPerCall(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase uSD per EM call; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardEmbeddingCostPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_reward_embedding_cost_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("cost") / calls


@synalinks_export("synalinks.metrics.AvgRewardEmbeddingCachedTokensPerCall")
class AvgRewardEmbeddingCachedTokensPerCall(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase cached tokens per EM call; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgRewardEmbeddingCachedTokensPerCall(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(
        self, name="avg_reward_embedding_cached_tokens_per_call", description=None
    ):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("cached_tokens") / calls


@synalinks_export("synalinks.metrics.RewardEmbeddingCachedTokens")
class RewardEmbeddingCachedTokens(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase cached embedding tokens; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingCachedTokens(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_embedding_cached_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cached_tokens"))


@synalinks_export("synalinks.metrics.RewardEmbeddingCacheHitRate")
class RewardEmbeddingCacheHitRate(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase embedding cache hit rate; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingCacheHitRate(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="reward_embedding_cache_hit_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        prompt = self._delta("prompt_tokens")
        if prompt <= 0:
            return 0.0
        return self._delta("cached_tokens") / prompt


@synalinks_export("synalinks.metrics.RewardEmbeddingFailedCalls")
class RewardEmbeddingFailedCalls(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase failed embedding calls; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingFailedCalls(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_embedding_failed_calls", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("failed_calls"))


@synalinks_export("synalinks.metrics.RewardEmbeddingFallbackActivations")
class RewardEmbeddingFallbackActivations(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase embedding fallbacks; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingFallbackActivations(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_embedding_fallback_activations", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("fallback_activations"))


@synalinks_export("synalinks.metrics.RewardEmbeddingErrorRate")
class RewardEmbeddingErrorRate(EmbeddingModelRewardsOperationalMetric):
    """Reward-phase embedding error rate; judge overhead, 0 without EM rewards.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.RewardEmbeddingErrorRate(),
        ],
    )
    ```
    """

    def __init__(self, name="reward_embedding_error_rate", description=None):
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
        "synalinks.metrics.EmbeddingModelOptimizersOperationalMetric",
        "synalinks.EmbeddingModelOptimizersOperationalMetric",
    ]
)
class EmbeddingModelOptimizersOperationalMetric(EmbeddingModelOperationalMetric):
    """Optimizer-phase embedding counter base; subclass it, don't compile it.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.EmbeddingModelOptimizersOperationalMetric(),
        ],
    )
    ```
    """

    _phase = "optimizer"


@synalinks_export("synalinks.metrics.OptimizerEmbeddingTokens")
class OptimizerEmbeddingTokens(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase embedded tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingTokens(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_embedding_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("tokens"))


@synalinks_export("synalinks.metrics.OptimizerEmbeddingVectors")
class OptimizerEmbeddingVectors(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase vectors produced; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingVectors(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_embedding_vectors", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("vectors"))


@synalinks_export("synalinks.metrics.OptimizerEmbeddingCost")
class OptimizerEmbeddingCost(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase embedding cost (USD); optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingCost(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_embedding_cost", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return float(self._delta("cost"))


@synalinks_export("synalinks.metrics.OptimizerEmbeddingThroughput")
class OptimizerEmbeddingThroughput(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase embedding calls per second; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingThroughput(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_embedding_throughput", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("calls") / wall


@synalinks_export("synalinks.metrics.AvgOptimizerEmbeddingLatency")
class AvgOptimizerEmbeddingLatency(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase seconds per EM call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerEmbeddingLatency(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_embedding_latency", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("elapsed_s") / calls


@synalinks_export("synalinks.metrics.OptimizerEmbeddingTokensPerSecond")
class OptimizerEmbeddingTokensPerSecond(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase embedded tokens per second; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingTokensPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_embedding_tokens_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("tokens") / wall


@synalinks_export("synalinks.metrics.OptimizerEmbeddingVectorsPerSecond")
class OptimizerEmbeddingVectorsPerSecond(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase vectors per second; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingVectorsPerSecond(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_embedding_vectors_per_second", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        wall = self._wall_clock_delta()
        if wall <= 0.0:
            return 0.0
        return self._delta("vectors") / wall


@synalinks_export("synalinks.metrics.AvgOptimizerEmbeddingTokensPerCall")
class AvgOptimizerEmbeddingTokensPerCall(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase tokens per EM call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerEmbeddingTokensPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_embedding_tokens_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("tokens") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerEmbeddingVectorsPerCall")
class AvgOptimizerEmbeddingVectorsPerCall(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase vectors per EM call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerEmbeddingVectorsPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_embedding_vectors_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("vectors") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerEmbeddingCostPerCall")
class AvgOptimizerEmbeddingCostPerCall(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase uSD per EM call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerEmbeddingCostPerCall(),
        ],
    )
    ```
    """

    def __init__(self, name="avg_optimizer_embedding_cost_per_call", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("cost") / calls


@synalinks_export("synalinks.metrics.AvgOptimizerEmbeddingCachedTokensPerCall")
class AvgOptimizerEmbeddingCachedTokensPerCall(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase cached tokens per EM call; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.AvgOptimizerEmbeddingCachedTokensPerCall(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(
        self, name="avg_optimizer_embedding_cached_tokens_per_call", description=None
    ):
        super().__init__(name=name, description=description)

    def result(self):
        calls = self._delta("calls")
        if calls <= 0:
            return 0.0
        return self._delta("cached_tokens") / calls


@synalinks_export("synalinks.metrics.OptimizerEmbeddingCachedTokens")
class OptimizerEmbeddingCachedTokens(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase cached embedding tokens; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingCachedTokens(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_embedding_cached_tokens", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("cached_tokens"))


@synalinks_export("synalinks.metrics.OptimizerEmbeddingCacheHitRate")
class OptimizerEmbeddingCacheHitRate(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase embedding cache hit rate; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingCacheHitRate(),
        ],
    )
    ```
    """

    direction = "up"

    def __init__(self, name="optimizer_embedding_cache_hit_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        prompt = self._delta("prompt_tokens")
        if prompt <= 0:
            return 0.0
        return self._delta("cached_tokens") / prompt


@synalinks_export("synalinks.metrics.OptimizerEmbeddingFailedCalls")
class OptimizerEmbeddingFailedCalls(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase failed embedding calls; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingFailedCalls(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_embedding_failed_calls", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("failed_calls"))


@synalinks_export("synalinks.metrics.OptimizerEmbeddingFallbackActivations")
class OptimizerEmbeddingFallbackActivations(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase embedding fallbacks; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingFallbackActivations(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_embedding_fallback_activations", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        return int(self._delta("fallback_activations"))


@synalinks_export("synalinks.metrics.OptimizerEmbeddingErrorRate")
class OptimizerEmbeddingErrorRate(EmbeddingModelOptimizersOperationalMetric):
    """Optimizer-phase embedding error rate; optimizer overhead, 0 outside training.

    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.OptimizerEmbeddingErrorRate(),
        ],
    )
    ```
    """

    def __init__(self, name="optimizer_embedding_error_rate", description=None):
        super().__init__(name=name, description=description)

    def result(self):
        failed = self._delta("failed_calls")
        total = self._delta("calls") + failed
        if total <= 0:
            return 0.0
        return failed / total
