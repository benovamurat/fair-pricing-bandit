"""Lagrangian relaxation of the fairness constraint.

Instead of a hard projection (see :class:`FairLinUCB`), this wrapper
augments the reward signal delivered to a base policy:

    reward_effective = reward - lambda_t * violation(group, price)

where the violation is a differentiable-in-spirit proxy for the per-step
contribution to the demographic parity gap. ``lambda_t`` is updated via
a standard dual-ascent rule

    lambda_{t+1} = max(0, lambda_t + eta * (gap_t - epsilon))

This approach keeps the base policy agnostic of fairness and lets the
Lagrangian multiplier auto-tune the aggressiveness of the constraint.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Protocol, Sequence

import numpy as np


class _BaseHasUpdate(Protocol):  # pragma: no cover - typing helper
    n_arms: int

    def select_arm(self, context: np.ndarray) -> int: ...
    def update(self, context: np.ndarray, arm: int, reward: float) -> None: ...


def _default_update_fn(lam: float, gap: float, epsilon: float, step: float) -> float:
    """Dual-ascent step."""
    new_lam = lam + step * (gap - epsilon)
    return float(max(0.0, new_lam))


class LagrangianFairBandit:
    """Wrap a base contextual bandit with a dual-ascent fairness penalty.

    Parameters
    ----------
    base_policy:
        Any object exposing ``select_arm(context) -> int`` and
        ``update(context, arm, reward) -> None`` (e.g. :class:`LinUCB`
        or :class:`LinearTS`).
    price_ladder:
        Discretised prices; used to express the violation signal in
        price units.
    epsilon:
        Target maximum gap between per-group mean prices.
    lambda_init:
        Starting value of the Lagrangian multiplier.
    step_size:
        Dual-ascent step size (``eta``).
    update_fn:
        Optional custom multiplier-update function with signature
        ``(lam, gap, epsilon, step_size) -> new_lam``. Defaults to the
        clipped dual-ascent rule.
    """

    def __init__(
        self,
        base_policy: _BaseHasUpdate,
        price_ladder: Sequence[float],
        epsilon: float = 2.0,
        lambda_init: float = 1.0,
        step_size: float = 0.05,
        update_fn: Optional[Callable[[float, float, float, float], float]] = None,
    ) -> None:
        price_ladder = np.asarray(price_ladder, dtype=float)
        if price_ladder.shape != (base_policy.n_arms,):
            raise ValueError("price_ladder must have shape (n_arms,)")
        if epsilon < 0:
            raise ValueError("epsilon must be >= 0")
        if lambda_init < 0:
            raise ValueError("lambda_init must be >= 0")
        if step_size <= 0:
            raise ValueError("step_size must be > 0")

        self.base = base_policy
        self.price_ladder = price_ladder
        self.epsilon = float(epsilon)
        self.lam = float(lambda_init)
        self.step_size = float(step_size)
        self.update_fn = update_fn or _default_update_fn

        self._group_price_sum: Dict[int, float] = {}
        self._group_count: Dict[int, int] = {}
        self._history_lambda: list[float] = [self.lam]
        self._history_gap: list[float] = []

    @property
    def n_arms(self) -> int:
        return self.base.n_arms

    def _group_mean(self, g: int) -> Optional[float]:
        n = self._group_count.get(g, 0)
        if n == 0:
            return None
        return self._group_price_sum[g] / n

    def _current_gap(self) -> float:
        means = [
            self._group_price_sum[g] / self._group_count[g]
            for g in self._group_count
            if self._group_count[g] > 0
        ]
        if len(means) < 2:
            return 0.0
        return float(max(means) - min(means))

    def _signed_violation(self, group: int, price: float) -> float:
        """Signed price excess of this group versus the cross-group mean.

        Positive means this group currently sits above the cross-group
        mean, so charging an additional high price *widens* the gap.
        """
        other_totals = [
            (self._group_price_sum[g], self._group_count[g])
            for g in self._group_count
            if g != group and self._group_count[g] > 0
        ]
        if not other_totals:
            return 0.0
        other_s = sum(s for s, _ in other_totals)
        other_n = sum(n for _, n in other_totals)
        other_mean = other_s / other_n
        my_mean = self._group_mean(group)
        if my_mean is None:
            return 0.0
        if my_mean >= other_mean:
            return max(0.0, price - other_mean)
        return max(0.0, other_mean - price)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def select_arm(self, context: np.ndarray, group: int) -> int:
        return int(self.base.select_arm(context))

    def update(
        self,
        context: np.ndarray,
        arm: int,
        reward: float,
        group: int,
    ) -> None:
        price = float(self.price_ladder[arm])
        violation = self._signed_violation(group, price)
        effective = float(reward) - self.lam * violation
        self.base.update(context, arm, effective)

        self._group_price_sum[group] = self._group_price_sum.get(group, 0.0) + price
        self._group_count[group] = self._group_count.get(group, 0) + 1

        gap = self._current_gap()
        self._history_gap.append(gap)
        self.lam = self.update_fn(self.lam, gap, self.epsilon, self.step_size)
        self._history_lambda.append(self.lam)

    def reset(self) -> None:
        if hasattr(self.base, "reset"):
            self.base.reset()
        self._group_price_sum.clear()
        self._group_count.clear()
        self._history_lambda = [self.lam]
        self._history_gap = []

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    @property
    def lambda_history(self) -> np.ndarray:
        return np.asarray(self._history_lambda, dtype=float)

    @property
    def gap_history(self) -> np.ndarray:
        return np.asarray(self._history_gap, dtype=float)

    def group_means(self) -> Dict[int, float]:
        return {
            g: self._group_price_sum[g] / self._group_count[g]
            for g in self._group_count
            if self._group_count[g] > 0
        }
