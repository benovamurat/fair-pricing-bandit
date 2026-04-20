"""LinUCB for priced-offer bandits.

Disjoint-arm LinUCB (Li et al. 2010). Each arm `a` (one discretised
price) carries its own ridge regressor estimating expected *revenue*
E[p_a * convert | x] as a linear function of the context `x`. The index
selected at round t is

    a_t = argmax_a  theta_a^T x_t + alpha * sqrt(x_t^T A_a^{-1} x_t)

The UCB bonus is scaled by `alpha`, which is the main exploration knob.
Per-round updates are rank-1 Sherman-Morrison on the inverse gram.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


class LinUCB:
    """Disjoint-arm LinUCB.

    Parameters
    ----------
    n_arms:
        Number of discretised prices.
    context_dim:
        Dimensionality of the context vector.
    alpha:
        Upper-confidence-bound width. Typical range 0.1--2.0.
    ridge:
        Ridge regularisation lambda (also the prior on A_a).
    seed:
        RNG seed (only used to break ties).
    """

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        alpha: float = 1.0,
        ridge: float = 1.0,
        seed: Optional[int] = 0,
    ) -> None:
        if n_arms < 1:
            raise ValueError("n_arms must be >= 1")
        if context_dim < 1:
            raise ValueError("context_dim must be >= 1")
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if ridge <= 0:
            raise ValueError("ridge must be > 0")

        self.n_arms = int(n_arms)
        self.d = int(context_dim)
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.rng = np.random.default_rng(seed)

        self.A: List[np.ndarray] = [self.ridge * np.eye(self.d) for _ in range(self.n_arms)]
        self.A_inv: List[np.ndarray] = [np.eye(self.d) / self.ridge for _ in range(self.n_arms)]
        self.b: List[np.ndarray] = [np.zeros(self.d) for _ in range(self.n_arms)]
        self.n_pulls: np.ndarray = np.zeros(self.n_arms, dtype=int)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def theta(self, arm: int) -> np.ndarray:
        return self.A_inv[arm] @ self.b[arm]

    def scores(self, context: np.ndarray) -> np.ndarray:
        """Per-arm LinUCB index (mean + UCB bonus)."""
        x = np.asarray(context, dtype=float)
        if x.shape != (self.d,):
            raise ValueError(f"context must have shape ({self.d},)")
        out = np.empty(self.n_arms, dtype=float)
        for a in range(self.n_arms):
            theta = self.A_inv[a] @ self.b[a]
            mean = float(theta @ x)
            bonus = self.alpha * float(np.sqrt(max(x @ self.A_inv[a] @ x, 0.0)))
            out[a] = mean + bonus
        return out

    def select_arm(self, context: np.ndarray) -> int:
        s = self.scores(context)
        max_val = s.max()
        ties = np.flatnonzero(s >= max_val - 1e-12)
        return int(self.rng.choice(ties))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def update(self, context: np.ndarray, arm: int, reward: float) -> None:
        """Rank-1 Sherman-Morrison update on A_a^{-1}."""
        if not 0 <= arm < self.n_arms:
            raise ValueError(f"arm {arm} out of range")
        x = np.asarray(context, dtype=float).reshape(self.d)

        A_inv = self.A_inv[arm]
        Ax = A_inv @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv[arm] = A_inv - np.outer(Ax, Ax) / denom
        self.A[arm] = self.A[arm] + np.outer(x, x)
        self.b[arm] = self.b[arm] + float(reward) * x
        self.n_pulls[arm] += 1

    def reset(self) -> None:
        self.A = [self.ridge * np.eye(self.d) for _ in range(self.n_arms)]
        self.A_inv = [np.eye(self.d) / self.ridge for _ in range(self.n_arms)]
        self.b = [np.zeros(self.d) for _ in range(self.n_arms)]
        self.n_pulls = np.zeros(self.n_arms, dtype=int)
