"""Uncertainty for success rates.

A success rate quoted without an interval is not a measurement. Every rate this
project reports is a binomial proportion over a finite number of episodes, so
every rate gets a Wilson score interval.

Wilson rather than the normal approximation because the normal approximation is
wrong exactly where this project lives: small n, and rates near 0 or 1. At
n = 30, p = 1.0 the normal interval is [1.0, 1.0] -- it claims certainty from 30
samples. Wilson gives [0.886, 1.0], which is the honest statement.

No SciPy dependency: the two-proportion test uses an error-function-based normal
CDF from the standard library, which is accurate to well past the precision any
of these numbers deserve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Two-sided z for a 95% interval.
Z95 = 1.959963984540054


@dataclass(frozen=True)
class Interval:
    """A point estimate with a confidence interval, all on [0, 1]."""

    point: float
    low: float
    high: float
    n: int
    k: int

    def pct(self, places: int = 1) -> str:
        """``62.1% [45.3, 76.8]`` -- the form that goes in a table cell."""
        return (
            f"{self.point * 100:.{places}f}% "
            f"[{self.low * 100:.{places}f}, {self.high * 100:.{places}f}]"
        )

    def compact(self, places: int = 1) -> str:
        """``62.1 ±15.8`` -- for when the table is already wide."""
        half = (self.high - self.low) / 2
        return f"{self.point * 100:.{places}f} ±{half * 100:.{places}f}"

    def as_dict(self) -> dict[str, float | int]:
        return {
            "point": round(self.point, 4),
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "n": self.n,
            "k": self.k,
        }


def wilson(k: int, n: int, z: float = Z95) -> Interval:
    """Wilson score interval for ``k`` successes in ``n`` trials.

    Returns a zero-width interval at the midpoint when ``n == 0`` so callers can
    format an empty cell without branching.
    """
    if n <= 0:
        return Interval(0.0, 0.0, 0.0, 0, 0)
    k = max(0, min(int(k), int(n)))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    low = max(0.0, centre - margin)
    high = min(1.0, centre + margin)
    # At k = 0 and k = n the bound is exactly 0 and 1; floating point lands a
    # few ulps short, which would otherwise break the low <= point <= high
    # invariant that every caller and every table formatter relies on.
    return Interval(p, min(low, p), max(high, p), n, k)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def two_proportion_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p-value for H0: the two success rates are equal.

    A pooled-variance z-test. Used only to answer "is this gap real or is it 90
    episodes of noise?" -- which, with n this small, is a question that needs
    asking before any difference goes in a write-up.
    """
    if n1 <= 0 or n2 <= 0:
        return 1.0
    p_pool = (k1 + k2) / (n1 + n2)
    if p_pool in (0.0, 1.0):
        return 1.0
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (k1 / n1 - k2 / n2) / se
    return 2.0 * (1.0 - _norm_cdf(abs(z)))


def significant(k1: int, n1: int, k2: int, n2: int, alpha: float = 0.05) -> bool:
    """Is the difference between two rates significant at ``alpha``?"""
    return two_proportion_p(k1, n1, k2, n2) < alpha


def mean_ci(values: list[float], z: float = Z95) -> tuple[float, float, float]:
    """``(mean, low, high)`` for a continuous quantity, e.g. latency or pose error."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, mean, mean
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = z * math.sqrt(var / n)
    return mean, mean - half, mean + half


def fmt_mean(values: list[float], unit: str = "", places: int = 2) -> str:
    """``0.42 ±0.08 mm`` from a list of samples."""
    mean, low, high = mean_ci(values)
    half = (high - low) / 2
    tail = f" {unit}" if unit else ""
    return f"{mean:.{places}f} ±{half:.{places}f}{tail}"
