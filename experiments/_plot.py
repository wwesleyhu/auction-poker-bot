"""Shared matplotlib styling: the validated reference palette from the dataviz guidance (categorical
slots in fixed order, blue<->red diverging pair with a gray midpoint), recessive grid and axes, and
text in text inks rather than series colors."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#ec4647", "#efefef", "#257de0"])


def style() -> None:
    plt.rcParams.update({
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
        "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight",
        "text.color": TEXT,
    })
