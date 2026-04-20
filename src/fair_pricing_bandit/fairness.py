"""Fairness metrics for pricing policies.

Three families are implemented:

1. **Demographic parity (DP):** expected price is equal across groups.
   Measured as the max-minus-min of per-group mean prices.

2. **Equal opportunity (EO):** conversion rate is equal across groups
   *among users whose willingness to pay exceeds the offered price*.
   When WTP is not observed (production) the ``positives_mask`` argument
   can be any ground-truth "eligible" indicator.

3. **Individual fairness (IF):** users with similar contexts see similar
   prices. Formalised as a Lipschitz condition
   |p(x) - p(x')| <= L * d(x, x').
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np


def _as_1d(a: Iterable[float]) -> np.ndarray:
    arr = np.asarray(a)
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D array, got shape {arr.shape}")
    return arr


def demographic_parity_gap(
    prices: Sequence[float],
    groups: Sequence[int],
) -> float:
    """Max gap between per-group mean prices.

    Returns 0.0 when only one group is present. A value of 0 means every
    group is offered the same average price.
    """
    p = _as_1d(prices).astype(float)
    g = _as_1d(groups).astype(int)
    if p.shape != g.shape:
        raise ValueError("prices and groups must align")
    unique = np.unique(g)
    if unique.size < 2:
        return 0.0
    means = np.array([p[g == u].mean() for u in unique])
    return float(means.max() - means.min())


def equal_opportunity_gap(
    prices: Sequence[float],
    groups: Sequence[int],
    conversions: Sequence[bool],
    positives_mask: Optional[Sequence[bool]] = None,
    wtp: Optional[Sequence[float]] = None,
) -> float:
    """Gap in conversion rate across groups on the "positive" subset.

    The positive subset is either ``positives_mask`` (if provided) or
    users for whom ``wtp >= price`` (if ``wtp`` is provided). One of the
    two must be given.

    Returns 0.0 when a group has no positive instances.
    """
    p = _as_1d(prices).astype(float)
    g = _as_1d(groups).astype(int)
    c = _as_1d(conversions).astype(bool)
    if positives_mask is None and wtp is None:
        raise ValueError("provide either positives_mask or wtp")
    if positives_mask is not None:
        mask = _as_1d(positives_mask).astype(bool)
    else:
        mask = _as_1d(wtp).astype(float) >= p
    if not (p.shape == g.shape == c.shape == mask.shape):
        raise ValueError("all inputs must have the same shape")

    unique = np.unique(g)
    if unique.size < 2:
        return 0.0
    rates = []
    for u in unique:
        sel = (g == u) & mask
        if sel.sum() == 0:
            return 0.0  # insufficient data -> not a gap we can claim
        rates.append(c[sel].mean())
    rates = np.asarray(rates, dtype=float)
    return float(rates.max() - rates.min())


def individual_fairness_violation(
    contexts: np.ndarray,
    prices: Sequence[float],
    threshold: float = 1.0,
    lipschitz: float = 10.0,
    sample_pairs: int = 2000,
    seed: Optional[int] = 0,
) -> float:
    """Fraction of sampled (i, j) pairs that violate Lipschitz fairness.

    A pair (i, j) violates the constraint when
        |price_i - price_j| > lipschitz * ||context_i - context_j||
    and ``||context_i - context_j|| <= threshold``. The threshold keeps
    us honest: users in completely different contexts are uninteresting
    for individual fairness.

    Sampling avoids O(n^2) blow-up.
    """
    X = np.asarray(contexts, dtype=float)
    p = _as_1d(prices).astype(float)
    if X.shape[0] != p.shape[0]:
        raise ValueError("contexts and prices must align along axis 0")

    n = X.shape[0]
    if n < 2:
        return 0.0

    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=sample_pairs)
    j = rng.integers(0, n, size=sample_pairs)
    same = i == j
    if same.any():
        j[same] = (j[same] + 1) % n

    diffs = X[i] - X[j]
    ctx_dist = np.linalg.norm(diffs, axis=1)
    price_dist = np.abs(p[i] - p[j])

    near = ctx_dist <= threshold
    if near.sum() == 0:
        return 0.0
    violations = price_dist[near] > lipschitz * ctx_dist[near]
    return float(violations.mean())


def price_gini(prices: Sequence[float]) -> float:
    """Gini coefficient of a price distribution (0 = uniform, 1 = extreme)."""
    p = _as_1d(prices).astype(float)
    if p.size == 0:
        return 0.0
    if np.any(p < 0):
        raise ValueError("Gini is undefined for negative values")
    if p.sum() == 0:
        return 0.0
    sorted_p = np.sort(p)
    n = p.size
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * sorted_p) - (n + 1) * sorted_p.sum()) / (n * sorted_p.sum()))
