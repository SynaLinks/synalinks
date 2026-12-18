# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import matplotlib.colors as mcolors
import numpy as np
from matplotlib import colormaps


def generate_distinct_colors(n):
    """Generate n distinct colors, maximizing perceptual difference.
    Args:
        n (int): The number of colors to generate.
    Returns:
        list: List of RGBA colors.
    """
    if n <= 20:
        # Use qualitative colormaps for small n
        cmap = colormaps["tab20"]
        colors = [cmap(i) for i in np.linspace(0, 1, n, endpoint=False)]
    else:
        # For larger n, sample hues in HSL space
        hues = np.linspace(0, 1, n, endpoint=False)
        colors = []
        for hue in hues:
            # Convert HSL to RGB (fixed saturation and lightness)
            rgb = mcolors.hsv_to_rgb([hue, 0.9, 0.7])
            colors.append(rgb)
    return colors


def history_records(history, per_step):
    """The metric values recorded by a `History` callback.

    Args:
        history (History): The training history.
        per_step (bool): Whether to return one value per training step
            instead of one per epoch.

    Returns:
        (dict): The list of values of each metric.
    """
    return history.step_history if per_step else history.history


def history_xlabel(xlabel, per_step):
    """Resolve the "auto" x-axis label of a training history plot.

    Args:
        xlabel (str): The requested label.
        per_step (bool): Whether the plot has one point per training step.

    Returns:
        (str): "Steps" or "Epochs" if `xlabel` is "auto", else `xlabel`.
    """
    if xlabel == "auto":
        return "Steps" if per_step else "Epochs"
    return xlabel
