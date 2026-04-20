"""Smoke + behaviour tests for :class:`LinUCB`."""

from __future__ import annotations

import numpy as np

from fair_pricing_bandit import LinUCB, PricingSimulator


def test_select_arm_returns_valid_index() -> None:
    pol = LinUCB(n_arms=5, context_dim=4, alpha=0.5, seed=0)
    x = np.array([0.3, -0.1, 0.4, 1.0])
    arm = pol.select_arm(x)
    assert 0 <= arm < 5


def test_update_is_sherman_morrison_consistent() -> None:
    pol = LinUCB(n_arms=3, context_dim=3, alpha=1.0, ridge=1.0, seed=0)
    x = np.array([1.0, 0.5, -0.2])
    pol.update(x, arm=1, reward=3.0)
    # A_inv * A should be identity (up to fp noise)
    prod = pol.A_inv[1] @ pol.A[1]
    np.testing.assert_allclose(prod, np.eye(3), atol=1e-9)


def test_learns_to_beat_uniform_on_simulator() -> None:
    sim = PricingSimulator(
        n_users=1500,
        group_dist=(0.5, 0.5),
        wtp_by_group=(25.0, 55.0),
        price_ladder=(10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0),
        seed=123,
    )
    pol = LinUCB(
        n_arms=sim.n_arms, context_dim=sim.context_dim, alpha=1.0, seed=0
    )
    rng = np.random.default_rng(0)

    horizon = 1200
    bandit_rev = 0.0
    uniform_rev = 0.0
    for _ in range(horizon):
        uid = sim.sample_user()
        ctx = sim.context_for(uid)
        arm = pol.select_arm(ctx)
        step = sim.step(arm=arm, user_id=uid)
        pol.update(ctx, arm, step.revenue)
        bandit_rev += step.revenue

        rand_arm = int(rng.integers(0, sim.n_arms))
        rand_step = sim.step(arm=rand_arm, user_id=uid)
        uniform_rev += rand_step.revenue

    # LinUCB should meaningfully beat uniform random arm selection.
    assert bandit_rev > 1.2 * uniform_rev, (
        f"LinUCB revenue {bandit_rev:.1f} did not beat uniform {uniform_rev:.1f}"
    )
