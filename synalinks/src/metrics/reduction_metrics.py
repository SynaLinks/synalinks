# Modified from: keras/src/metrics/reduction_metrics.py
# Original authors: François Chollet et al. (Keras Team)
# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import inspect
from typing import Optional

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import DataModel
from synalinks.src.backend.common import numpy
from synalinks.src.metrics.metric import Metric
from synalinks.src.metrics.metric import apply_masks
from synalinks.src.metrics.metric import mask_data_models
from synalinks.src.saving import serialization_lib
from synalinks.src.utils.python_utils import accepts_argument
from synalinks.src.utils.python_utils import docstring_summary


def reduce_to_samplewise_values(values, reduce_fn):
    values = numpy.convert_to_tensor(values)
    values_ndim = len(values.shape)
    if values_ndim > 1:
        values = reduce_fn(values, axis=list(range(1, values_ndim)))
    return values


class Total(DataModel):
    total: float = 0.0


@synalinks_export("synalinks.metrics.Sum")
class Sum(Metric):
    """Running (weighted) sum; a building block for custom metrics, not a score.

    For example, if `values` is `[1, 3, 5, 7]` then their sum is 16.

    This metric creates one variable, `total`.
    This is ultimately returned as the sum value.


    Compilation example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.Sum(),
        ],
    )
    ```

    Args:
        name (str): (Optional) string name of the metric instance.
        in_mask (list): (Optional) list of keys to keep to compute the metric.
        out_mask (list): (Optional) list of keys to remove to compute the metric.
        in_mask_pattern (str): (Optional) Regex pattern; fields whose names match
            are kept (combined with ``in_mask`` via OR).
        out_mask_pattern (str): (Optional) Regex pattern; fields whose names match
            are dropped (combined with ``out_mask`` via OR).

    Example:

    ```python
    >>> m = metrics.Sum()
    >>> m.update_state([1, 3, 5, 7])
    >>> m.result()
    16.0
    ```
    """

    def __init__(
        self,
        name="sum",
        description=None,
        in_mask=None,
        out_mask=None,
        in_mask_pattern=None,
        out_mask_pattern=None,
    ):
        super().__init__(
            name=name,
            in_mask=in_mask,
            out_mask=out_mask,
            in_mask_pattern=in_mask_pattern,
            out_mask_pattern=out_mask_pattern,
            description=description,
        )
        self.total = self.add_variable(
            data_model=Total,
            name="total",
        )

    async def update_state(self, values):
        values = reduce_to_samplewise_values(values, reduce_fn=numpy.sum)
        total = self.total.get("total")
        self.total.update({"total": float(total + numpy.sum(values))})

    def reset_state(self):
        self.total.assign(Total())

    def result(self):
        return self.total.get("total")


class TotalWithCount(DataModel):
    total: float = 0.0
    count: int = 0


@synalinks_export("synalinks.metrics.Mean")
class Mean(Metric):
    """Running (weighted) mean; a building block for custom metrics, not a score.

    For example, if values is `[1, 3, 5, 7]` then the mean is 4.

    This metric creates two variables, `total` and `count`.
    The mean value returned is simply `total` divided by `count`.


    Compilation example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.Mean(),
        ],
    )
    ```

    Args:
        name (str): (Optional) string name of the metric instance.
        in_mask (list): (Optional) list of keys to keep to compute the metric.
        out_mask (list): (Optional) list of keys to remove to compute the metric.
        in_mask_pattern (str): (Optional) Regex pattern; fields whose names match
            are kept (combined with ``in_mask`` via OR).
        out_mask_pattern (str): (Optional) Regex pattern; fields whose names match
            are dropped (combined with ``out_mask`` via OR).

    Example:

    ```python
    >>> m = Mean()
    >>> m.update_state([1, 3, 5, 7])
    >>> m.result()
    4.0
    ```
    """

    def __init__(
        self,
        name="mean",
        description=None,
        in_mask=None,
        out_mask=None,
        in_mask_pattern=None,
        out_mask_pattern=None,
    ):
        super().__init__(
            name=name,
            in_mask=in_mask,
            out_mask=out_mask,
            in_mask_pattern=in_mask_pattern,
            out_mask_pattern=out_mask_pattern,
            description=description,
        )
        self.total_with_count = self.add_variable(
            data_model=TotalWithCount, name="total_with_count"
        )

    async def update_state(self, values):
        values = reduce_to_samplewise_values(values, reduce_fn=numpy.mean)
        total = self.total_with_count.get("total")
        self.total_with_count.update({"total": float(total + numpy.sum(values))})
        if len(values.shape) >= 1:
            num_samples = numpy.shape(values)[0]
        else:
            num_samples = 1
        count = self.total_with_count.get("count")
        self.total_with_count.update({"count": int(count + num_samples)})

    def reset_state(self):
        self.total_with_count.assign(TotalWithCount())

    def result(self):
        return float(
            numpy.divide_no_nan(
                self.total_with_count.get("total"),
                self.total_with_count.get("count"),
            )
        )


class RewardStats(DataModel):
    total: float = 0.0
    count: int = 0
    min: Optional[float] = None
    max: Optional[float] = None


class RewardTracker(Metric):
    """Track per-sample rewards and report them with the reward's reduction.

    Statistics are kept over every sample seen since the last reset, so the
    result does not depend on how the samples were split into batches.
    ``"none"``/``None`` report the mean, like the other scalar reward consumers.

    Args:
        reduction (str): One of ``"mean"``, ``"sum"``, ``"min"``, ``"max"``,
            ``"none"`` or ``None``.
        name (str): Optional name of the tracker.
    """

    def __init__(self, reduction="mean", name="reward", description=None):
        super().__init__(name=name, description=description)
        self.reduction = reduction
        self.stats = self.add_variable(data_model=RewardStats, name="total_with_count")

    async def update_state(self, values):
        values = numpy.convert_to_tensor(values).ravel()
        if not values.size:
            return
        current_min = self.stats.get("min")
        current_max = self.stats.get("max")
        batch_min = float(numpy.min(values))
        batch_max = float(numpy.max(values))
        self.stats.update(
            {
                "total": float(self.stats.get("total") + numpy.sum(values)),
                "count": int(self.stats.get("count") + values.size),
                "min": batch_min if current_min is None else min(current_min, batch_min),
                "max": batch_max if current_max is None else max(current_max, batch_max),
            }
        )

    def reset_state(self):
        self.stats.assign(RewardStats())

    def result(self):
        if not self.stats.get("count"):
            return 0.0
        if self.reduction == "sum":
            return float(self.stats.get("total"))
        if self.reduction in ("min", "max"):
            return float(self.stats.get(self.reduction))
        return float(
            numpy.divide_no_nan(self.stats.get("total"), self.stats.get("count"))
        )


@synalinks_export("synalinks.metrics.MeanMetricWrapper")
class MeanMetricWrapper(Mean):
    """Average a per-sample function as a metric; for stateless custom metrics.

    You could use this class to quickly build a mean metric from a function. The
    function needs to have the signature `fn(y_true, y_pred)` and return a
    per-sample reward array. `MeanMetricWrapper.result()` will return
    the average metric value across all samples seen so far.


    Example:

    ```python
    program.compile(
        metrics=[
            synalinks.metrics.MeanMetricWrapper(
                synalinks.rewards.exact_match,
                in_mask=["answer"],
            ),
        ],
    )
    ```

    Args:
        fn (callable): The metric function to wrap, with signature
            `fn(y_true, y_pred, **kwargs)`.
        name (str): (Optional) string name of the metric instance.
        in_mask (list): (Optional) list of keys to keep to compute the metric.
        out_mask (list): (Optional) list of keys to remove to compute the metric.
        in_mask_pattern (str): (Optional) Regex pattern; fields whose names match
            are kept (combined with ``in_mask`` via OR).
        out_mask_pattern (str): (Optional) Regex pattern; fields whose names match
            are dropped (combined with ``out_mask`` via OR).
        **kwargs (keyword arguments): Keyword arguments to pass on to `fn`.
    """

    def __init__(
        self,
        fn,
        name=None,
        description=None,
        in_mask=None,
        out_mask=None,
        in_mask_pattern=None,
        out_mask_pattern=None,
        **kwargs,
    ):
        super().__init__(
            name=name,
            in_mask=in_mask,
            out_mask=out_mask,
            in_mask_pattern=in_mask_pattern,
            out_mask_pattern=out_mask_pattern,
            description=description,
        )
        self._fn = fn
        self._fn_kwargs = kwargs
        if description is None and type(self) is MeanMetricWrapper:
            self.description = docstring_summary(fn)

    async def update_state(self, y_true, y_pred, x=None):
        masks = {
            "in_mask": self.in_mask,
            "in_mask_pattern": self.in_mask_pattern,
            "out_mask": self.out_mask,
            "out_mask_pattern": self.out_mask_pattern,
        }
        y_true, y_pred = apply_masks(y_true, y_pred, **masks)
        kwargs = dict(self._fn_kwargs)
        if accepts_argument(self._fn, "x"):
            kwargs["x"] = mask_data_models(x)  # Masks select y_true/y_pred fields.
        values = await self._fn(y_true, y_pred, **kwargs)
        # No grade counts as 0.0 (as for rewards), not as a NaN sample.
        return await super().update_state(0.0 if values is None else values)

    async def close(self):
        """Close the reward this metric wraps (a judge's program). Idempotent."""
        closer = getattr(self._fn, "close", None)
        if closer is not None and inspect.iscoroutinefunction(closer):
            await closer()

    def get_config(self):
        """Returns the serializable config of the metric."""
        base_config = super().get_config()
        config = {
            "fn": serialization_lib.serialize_synalinks_object(self._fn),
        }
        config.update(self._fn_kwargs)
        return {**base_config, **config}

    @classmethod
    def from_config(cls, config):
        fn = serialization_lib.deserialize_synalinks_object(config.pop("fn"))
        return cls(fn=fn, **config)
