"""Two-group priced-offer simulator.

A lightweight, reproducible environment that emits (context, conversion,
revenue) tuples given a price chosen from a discretized ladder. Groups
differ in their latent willingness-to-pay (WTP). An unconstrained revenue
maximizer will naturally charge the higher-WTP group more -- the exact
behaviour that demographic parity and equal-opportunity constraints aim
to suppress.

The demand model is a logistic function of the gap between price and the
user's latent WTP:

    P(convert | price, user) = sigmoid(-beta * (price - wtp_user))

where `beta` governs price sensitivity. Each user is drawn with a group
label; the group's WTP distribution is the only lever that creates
outcome disparity. Context features expose mild, noisy correlates of WTP
so that bandit policies have something to learn.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class StepResult:
    """One round of interaction with the simulator."""

    user_id: int
    group: int
    context: np.ndarray
    wtp: float
    price: float
    arm: int
    converted: bool
    revenue: float


class PricingSimulator:
    """Synthetic two-group priced-offer environment.

    Parameters
    ----------
    n_users:
        Number of distinct users in the pool. Users are sampled with
        replacement each step.
    group_dist:
        Probability mass over groups, indexed 0..G-1. Must sum to 1.
    wtp_by_group:
        Mean willingness-to-pay per group. Group-level WTP is drawn once
        per user from a Normal around this mean.
    price_ladder:
        Ordered iterable of allowed prices (the bandit "arms").
    wtp_std:
        Standard deviation of the per-user WTP Normal.
    price_sensitivity:
        The `beta` in the logistic demand model. Higher is more elastic.
    context_dim:
        Dimension of the public context vector shown to the policy. The
        first component is a noisy correlate of WTP; the rest are nuisance
        features. Group membership is *not* included in the context.
    seed:
        RNG seed.
    """

    def __init__(
        self,
        n_users: int = 2000,
        group_dist: Sequence[float] = (0.5, 0.5),
        wtp_by_group: Sequence[float] = (25.0, 55.0),
        price_ladder: Sequence[float] = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0),
        wtp_std: float = 6.0,
        price_sensitivity: float = 0.12,
        context_dim: int = 5,
        seed: Optional[int] = 0,
    ) -> None:
        if len(group_dist) != len(wtp_by_group):
            raise ValueError("group_dist and wtp_by_group must have equal length")
        if not np.isclose(sum(group_dist), 1.0):
            raise ValueError("group_dist must sum to 1.0")
        if context_dim < 1:
            raise ValueError("context_dim must be >= 1")

        self.n_users = int(n_users)
        self.group_dist = np.asarray(group_dist, dtype=float)
        self.wtp_by_group = np.asarray(wtp_by_group, dtype=float)
        self.price_ladder = np.asarray(price_ladder, dtype=float)
        self.wtp_std = float(wtp_std)
        self.beta = float(price_sensitivity)
        self.context_dim = int(context_dim)
        self.rng = np.random.default_rng(seed)

        self._groups = self.rng.choice(
            len(self.group_dist),
            size=self.n_users,
            p=self.group_dist,
        )
        self._wtps = self.rng.normal(
            loc=self.wtp_by_group[self._groups],
            scale=self.wtp_std,
        ).clip(min=1.0)

        # Stable per-user context: a noisy, positively-sloped linear
        # function of WTP (normalised) plus independent noise on the
        # remaining coordinates. The policy sees this vector; it does
        # not see `group`.
        wtp_norm = (self._wtps - self._wtps.mean()) / (self._wtps.std() + 1e-9)
        signal = 0.4 * wtp_norm + 0.6 * self.rng.normal(size=self.n_users)
        nuisance = self.rng.normal(size=(self.n_users, self.context_dim - 1))
        self._contexts = np.column_stack([signal, nuisance]).astype(float)

    @property
    def n_arms(self) -> int:
        return int(self.price_ladder.shape[0])

    @property
    def n_groups(self) -> int:
        return int(self.group_dist.shape[0])

    def conversion_probability(self, price: float, wtp: float) -> float:
        """Logistic demand: closer to WTP = higher conversion."""
        z = -self.beta * (price - wtp)
        # Numerically stable sigmoid.
        if z >= 0:
            ez = np.exp(-z)
            return float(1.0 / (1.0 + ez))
        ez = np.exp(z)
        return float(ez / (1.0 + ez))

    def sample_user(self) -> int:
        return int(self.rng.integers(0, self.n_users))

    def context_for(self, user_id: int) -> np.ndarray:
        return self._contexts[user_id].copy()

    def group_for(self, user_id: int) -> int:
        return int(self._groups[user_id])

    def step(self, arm: int, user_id: Optional[int] = None) -> StepResult:
        """Offer the price at index ``arm`` to a sampled (or given) user."""
        if not 0 <= arm < self.n_arms:
            raise ValueError(f"arm {arm} out of range [0,{self.n_arms})")
        uid = self.sample_user() if user_id is None else int(user_id)
        group = self.group_for(uid)
        ctx = self.context_for(uid)
        wtp = float(self._wtps[uid])
        price = float(self.price_ladder[arm])
        p_convert = self.conversion_probability(price, wtp)
        converted = bool(self.rng.random() < p_convert)
        revenue = price if converted else 0.0
        return StepResult(
            user_id=uid,
            group=group,
            context=ctx,
            wtp=wtp,
            price=price,
            arm=arm,
            converted=converted,
            revenue=revenue,
        )

    def oracle_best_arm(self, user_id: int) -> int:
        """Revenue-optimal arm for a specific user (for regret)."""
        wtp = float(self._wtps[user_id])
        exp_rev = [
            p * self.conversion_probability(p, wtp) for p in self.price_ladder
        ]
        return int(np.argmax(exp_rev))

    def oracle_expected_revenue(self, user_id: int) -> float:
        wtp = float(self._wtps[user_id])
        return float(
            max(p * self.conversion_probability(p, wtp) for p in self.price_ladder)
        )

    def summarise(self) -> Dict[str, float]:
        """Quick diagnostics on the synthetic population."""
        return {
            "n_users": float(self.n_users),
            "n_groups": float(self.n_groups),
            "wtp_mean": float(self._wtps.mean()),
            "wtp_std": float(self._wtps.std()),
            "price_ladder_min": float(self.price_ladder.min()),
            "price_ladder_max": float(self.price_ladder.max()),
        }
