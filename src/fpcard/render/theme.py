"""Shared style primitives for the card: colours, typography, diverging colormap.

Conservative matplotlib-only styling so the card renders identically in `marimo run`
and in the WASM export. Pyodide-friendly — no scipy, no seaborn.
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

# Diverging palette around the 50th percentile (Savant convention).
# Soft red → grey → deep blue, avoiding saturated extremes that read as "alerts".
_DIVERGING_COLORS = [
    "#C44B5F",  # p ≈ 5   (poor)
    "#E4A6A6",  # p ≈ 25
    "#CDCDCD",  # p ≈ 50  (neutral)
    "#6FA8D1",  # p ≈ 75
    "#2A60A8",  # p ≈ 95  (elite)
]
DIVERGING = LinearSegmentedColormap.from_list("fpcard_diverging", _DIVERGING_COLORS, N=256)


def percentile_color(p: float) -> tuple[float, float, float, float]:
    """Map a 0-100 percentile value onto the diverging scale."""
    return DIVERGING(max(0.0, min(1.0, p / 100.0)))


# Typography: one sans-serif family for labels, one monospace family for numbers.
# Use fonts matplotlib ships with; no external dependencies at runtime.
FONT_LABELS = "DejaVu Sans"
FONT_NUMBERS = "DejaVu Sans Mono"

CARD_BG = "#FAFAFA"
PANEL_BG = "#FFFFFF"
RULE = "#E0E0E0"
TEXT = "#1E1E1E"
TEXT_MUTED = "#6C6C6C"
FOCAL = "#1E1E1E"  # colour of the focal-player marker on distribution strips
DIST_STRIP = "#C9C9C9"  # colour of the KDE peer-distribution strip


def configure_matplotlib() -> None:
    """Set matplotlib rcParams so every figure lands with consistent style."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": CARD_BG,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": RULE,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "font.family": FONT_LABELS,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": CARD_BG,
            "savefig.dpi": 144,
        }
    )
