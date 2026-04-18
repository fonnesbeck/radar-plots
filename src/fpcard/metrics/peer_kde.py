"""Tiny numpy-only Gaussian KDE for peer-distribution strips.

Used by Panel B to draw a density ridge behind each metric row without pulling in
scipy at runtime (which would break WASM export). Silverman's rule bandwidth is
good enough for the visual ridge — we're not doing inference here.
"""

from __future__ import annotations

import numpy as np


def silverman_bandwidth(values: np.ndarray) -> float:
    std = float(values.std(ddof=1)) if len(values) > 1 else 1.0
    n = len(values)
    if std <= 0 or n < 2:
        return 1.0
    return 1.06 * std * n ** (-0.2)


def gaussian_kde(
    values: np.ndarray, grid: np.ndarray, bandwidth: float | None = None
) -> np.ndarray:
    """Evaluate a 1D Gaussian KDE at `grid` points. O(|values| * |grid|)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.zeros_like(grid)
    bw = bandwidth if bandwidth is not None else silverman_bandwidth(values)
    bw = max(bw, 1e-9)
    z = (grid[:, None] - values[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(values) * bw * np.sqrt(2 * np.pi))
