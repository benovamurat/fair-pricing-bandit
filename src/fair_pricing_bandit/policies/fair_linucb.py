"""LinUCB with a demographic-parity projection.

The wrapped :class:`LinUCB` produces per-arm scores as usual. Before
sampling an arm, the policy adjusts the *per-group* arm distribution so
that expected price per group stays within ``epsilon`` of the running
cross-group mean. Concretely, for the arriving group ``g``:

1. Compute LinUCB scores s for the context x.
2. Form a softmax-temperature distribution pi over arms.
3. Compute E_pi[price] = sum_a pi_a * price_a.
4. If the running mean prices across all groups already have a gap
   greater than ``epsilon`` after this step, tilt pi toward cheaper or
   costlier arms (whichever closes the gap) via a bisection search over
   a scalar tilt strength.
5. Sample an arm from the tilted distribution.

This is a soft, projected-gradient-style enforcement: the policy still
explores and still follows revenue signal, but the distribution over
arms is nudged toward the feasibility set whenever demographic parity
is at risk of violation.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from fair_pricing_bandit.policies.linucb import LinUCB


class FairLinUCB:
    """Demographic-parity-constrained LinUCB.

    Parameters
    ----------
    n_arms, context_dim, alpha, ridge:
        Passed through to :class:`LinUCB`.
    price_ladder:
        The discretised prices corresponding to each arm. Required so
        the constraint can be expressed in units of price.
    epsilon:
        Maximum tolerated gap (max - min) between per-group running mean
        prices. The enforcement is soft but tightens as epsilon shrinks.
    temperature:
        Softmax temperature applied to LinUCB scores before tilting.
        Smaller means closer to argmax.
    warmup:
        Number of rounds per group with unconstrained play so the
        running means are not dominated by a cold-start bias. Defaults
        to ``max(5, 2 * n_arms)``.
    seed:
        RNG seed for arm sampling.
    """

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        price_ladder: Sequence[float],
        alpha: float = 1.0,
        ridge: float = 1.0,
        epsilon: float = 2.0,
        temperature: float = 4.0,
        warmup: Optional[int] = None,
        seed: Optional[int] = 0,
    ) -> None:
        price_ladder = np.asarray(price_ladder, dtype=float)
        if price_ladder.shape != (n_arms,):
            raise ValueError("price_ladder must have shape (n_arms,)")
        if epsilon < 0:
            raise ValueError("epsilon must be >= 0")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")

        self.base = LinUCB(
            n_arms=n_arms,
            context_dim=context_dim,
            alpha=alpha,
            ridge=ridge,
            seed=seed,
        )
        self.price_ladder = price_ladder
        self.epsilon = float(epsilon)
        self.temperature = float(temperature)
        self.warmup = int(warmup) if warmup is not None else max(5, 2 * n_arms)
        self.rng = np.random.default_rng(seed)

        self._group_price_sum: Dict[int, float] = {}
        self._group_count: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def n_arms(self) -> int:
        return self.base.n_arms

    def _group_mean(self, g: int) -> Optional[float]:
        n = self._group_count.get(g, 0)
        if n == 0:
            return None
        return self._group_price_sum[g] / n

    def _other_group_global_mean(self, g: int) -> Optional[float]:
        tot_s, tot_n = 0.0, 0
        for gg, s in self._group_price_sum.items():
            if gg == g:
                continue
            tot_s += s
            tot_n += self._group_count[gg]
        if tot_n == 0:
            return None
        return tot_s / tot_n

    def _cross_group_gap(self) -> float:
        means = [
            self._group_price_sum[g] / self._group_count[g]
            for g in self._group_count
            if self._group_count[g] > 0
        ]
        if len(means) < 2:
            return 0.0
        return float(max(means) - min(means))

    def _softmax(self, scores: np.ndarray) -> np.ndarray:
        z = scores / self.temperature
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def _tilted(self, pi: np.ndarray, tilt: float) -> np.ndarray:
        """Multiplicative tilt along the price axis.

        ``tilt > 0`` raises the probability of cheaper arms (reducing
        expected price); ``tilt < 0`` raises the probability of costlier
        arms. Mean price is a monotone function of ``tilt`` (decreasing),
        which lets us bisect for a target mean.
        """
        w = np.exp(-tilt * self.price_ladder / max(self.price_ladder.max(), 1.0))
        out = pi * w
        return out / out.sum()

    def _expected_price(self, pi: np.ndarray) -> float:
        return float(np.dot(pi, self.price_ladder))

    def _project_to_feasible(
        self,
        pi: np.ndarray,
        target_mean: float,
    ) -> np.ndarray:
        """Find a tilt so E_pi[price] lands inside an epsilon ball of target."""
        current = self._expected_price(pi)
        if abs(current - target_mean) <= self.epsilon:
            return pi

        # Bisection on the scalar tilt in a wide range. Monotonicity
        # guarantees a unique solution when one exists on the ladder.
        lo, hi = -12.0, 12.0
        # Adjust direction so lo yields highest mean, hi yields lowest.
        mean_lo = self._expected_price(self._tilted(pi, lo))
        mean_hi = self._expected_price(self._tilted(pi, hi))
        # Ensure mean_lo > mean_hi.
        if mean_lo < mean_hi:
            lo, hi = hi, lo
            mean_lo, mean_hi = mean_hi, mean_lo

        # Clamp target into what tilting can achieve on this ladder.
        clamped = min(max(target_mean, mean_hi), mean_lo)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            m = self._expected_price(self._tilted(pi, mid))
            if m > clamped:
                lo = mid
            else:
                hi = mid
            if abs(m - clamped) < 1e-4:
                break
        return self._tilted(pi, 0.5 * (lo + hi))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def select_arm(self, context: np.ndarray, group: int) -> int:
        scores = self.base.scores(context)
        pi = self._softmax(scores)

        n = self._group_count.get(group, 0)
        other_mean = self._other_group_global_mean(group)
        gap_now = self._cross_group_gap()
        # In warmup or if no other groups have been observed, play as
        # pure LinUCB (but still respect temperature for exploration).
        if n < self.warmup or other_mean is None:
            return int(self.rng.choice(self.n_arms, p=pi))

        my_mean = self._group_mean(group)
        assert my_mean is not None  # n >= warmup guarantees this

        # If already feasible and this group's mean is within epsilon of
        # the other groups, play softmax directly.
        if gap_now <= self.epsilon and abs(my_mean - other_mean) <= self.epsilon:
            return int(self.rng.choice(self.n_arms, p=pi))

        # Otherwise tilt toward the global cross-group mean. The target
        # for this group is the midpoint, capped by epsilon.
        target_step = (other_mean + my_mean) / 2.0
        if my_mean > other_mean + self.epsilon:
            target = max(target_step, other_mean - self.epsilon + 1e-6)
        elif my_mean < other_mean - self.epsilon:
            target = min(target_step, other_mean + self.epsilon - 1e-6)
        else:
            target = target_step

        pi_proj = self._project_to_feasible(pi, target)
        return int(self.rng.choice(self.n_arms, p=pi_proj))

    def update(
        self,
        context: np.ndarray,
        arm: int,
        reward: float,
        group: int,
    ) -> None:
        self.base.update(context, arm, reward)
        price = float(self.price_ladder[arm])
        self._group_price_sum[group] = self._group_price_sum.get(group, 0.0) + price
        self._group_count[group] = self._group_count.get(group, 0) + 1

    def reset(self) -> None:
        self.base.reset()
        self._group_price_sum.clear()
        self._group_count.clear()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def group_means(self) -> Dict[int, float]:
        return {
            g: self._group_price_sum[g] / self._group_count[g]
            for g in self._group_count
            if self._group_count[g] > 0
        }
