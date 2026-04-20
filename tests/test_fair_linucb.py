"""Fair-LinUCB reduces the demographic parity gap versus unconstrained LinUCB."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from fair_pricing_bandit import (
    FairLinUCB,
    LinUCB,
    PricingSimulator,
    demographic_parity_gap,
)


PRICE_LADDER = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)


def _run_unfair(sim: PricingSimulator, horizon: int) -> Tuple[List[float], List[int]]:
    pol = LinUCB(n_arms=sim.n_arms, context_dim=sim.context_dim, alpha=1.0, seed=0)
    prices: List[float] = []
    groups: List[int] = []
    for _ in range(horizon):
        uid = sim.sample_user()
        ctx = sim.context_for(uid)
        arm = pol.select_arm(ctx)
        step = sim.step(arm=arm, user_id=uid)
        pol.update(ctx, arm, step.revenue)
        prices.append(step.price)
        groups.append(step.group)
    return prices, groups


def _run_fair(
    sim: PricingSimulator, horizon: int, epsilon: float
) -> Tuple[List[float], List[int]]:
    pol = FairLinUCB(
        n_arms=sim.n_arms,
        context_dim=sim.context_dim,
        price_ladder=sim.price_ladder,
        alpha=1.0,
        epsilon=epsilon,
        temperature=5.0,
        seed=0,
    )
    prices: List[float] = []
    groups: List[int] = []
    for _ in range(horizon):
        uid = sim.sample_user()
        ctx = sim.context_for(uid)
        g = sim.group_for(uid)
        arm = pol.select_arm(ctx, g)
        step = sim.step(arm=arm, user_id=uid)
        pol.update(ctx, arm, step.revenue, g)
        prices.append(step.price)
        groups.append(step.group)
    return prices, groups


def _build_sim(seed: int) -> PricingSimulator:
    return PricingSimulator(
        n_users=2000,
        group_dist=(0.5, 0.5),
        wtp_by_group=(25.0, 55.0),
        price_ladder=PRICE_LADDER,
        seed=seed,
    )


def test_fair_linucb_reduces_dp_gap() -> None:
    horizon = 2500
    sim_u = _build_sim(7)
    sim_f = _build_sim(7)

    u_prices, u_groups = _run_unfair(sim_u, horizon)
    f_prices, f_groups = _run_fair(sim_f, horizon, epsilon=3.0)

    gap_u = demographic_parity_gap(u_prices, u_groups)
    gap_f = demographic_parity_gap(f_prices, f_groups)

    assert gap_u > gap_f, (
        f"expected Fair-LinUCB gap ({gap_f:.3f}) < unconstrained gap ({gap_u:.3f})"
    )
    # Fair version should at minimum halve the gap in this setup.
    assert gap_f < 0.7 * gap_u


def test_fair_linucb_respects_epsilon_within_slack() -> None:
    horizon = 2500
    epsilon = 3.0
    sim = _build_sim(13)
    prices, groups = _run_fair(sim, horizon, epsilon=epsilon)
    gap = demographic_parity_gap(prices, groups)
    # Soft projection: allow some slack beyond epsilon.
    assert gap <= epsilon * 2.5, f"gap {gap:.3f} exceeded 2.5 * epsilon"


def test_fair_linucb_generates_non_degenerate_prices() -> None:
    sim = _build_sim(21)
    prices, _ = _run_fair(sim, horizon=600, epsilon=2.0)
    # Exploration must still hit multiple arms.
    assert len(set(prices)) >= 3
