"""Thompson Sampling for priced-offer bandits (linear-Gaussian).

One Bayesian linear regressor per arm. The posterior over the per-arm
weight vector is Normal with covariance ``sigma^2 * A^{-1}`` and mean
``A^{-1} b``. At each round a sample theta_a is drawn per arm and the
arm maximising ``theta_a^T x`` is played.

Reference: Agrawal & Goyal (2013), "Thompson Sampling for Contextual
Bandits with Linear Payoffs".
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np


class LinearTS:
    """Contextual Thompson Sampling with a Gaussian likelihood.

    Parameters
    ----------
    n_arms:
        Number of discretised prices.
    context_dim:
        Dimensionality of the context vector.
    v:
        Posterior-scale parameter. Larger values widen the posterior and
        therefore increase exploration.
    ridge:
        Ridge prior precision on the weights.
    seed:
        RNG seed for posterior sampling.
    """

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        v: float = 1.0,
        ridge: float = 1.0,
        seed: Optional[int] = 0,
    ) -> None:
        if n_arms < 1:
            raise ValueError("n_arms must be >= 1")
        if context_dim < 1:
            raise ValueError("context_dim must be >= 1")
        if v <= 0:
            raise ValueError("v must be > 0")
        if ridge <= 0:
            raise ValueError("ridge must be > 0")

        self.n_arms = int(n_arms)
        self.d = int(context_dim)
        self.v = float(v)
        self.ridge = float(ridge)
        self.rng = np.random.default_rng(seed)

        self.A: List[np.ndarray] = [self.ridge * np.eye(self.d) for _ in range(self.n_arms)]
        self.A_inv: List[np.ndarray] = [np.eye(self.d) / self.ridge for _ in range(self.n_arms)]
        self.b: List[np.ndarray] = [np.zeros(self.d) for _ in range(self.n_arms)]
        self.n_pulls: np.ndarray = np.zeros(self.n_arms, dtype=int)

    def _posterior_sample(self, arm: int) -> np.ndarray:
        mean = self.A_inv[arm] @ self.b[arm]
        cov = (self.v ** 2) * self.A_inv[arm]
        # Guarantee symmetry / PSD-ness numerically.
        cov = 0.5 * (cov + cov.T)
        return self.rng.multivariate_normal(mean, cov, check_valid="warn")

    def scores(self, context: np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=float)
        if x.shape != (self.d,):
            raise ValueError(f"context must have shape ({self.d},)")
        out = np.empty(self.n_arms, dtype=float)
        for a in range(self.n_arms):
            theta = self._posterior_sample(a)
            out[a] = float(theta @ x)
        return out

    def select_arm(self, context: np.ndarray) -> int:
        return int(np.argmax(self.scores(context)))

    def update(self, context: np.ndarray, arm: int, reward: float) -> None:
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
