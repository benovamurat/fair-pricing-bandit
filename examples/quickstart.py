"""Unfair vs. fair LinUCB on the two-group pricing simulator.

Runs three policies on the same synthetic stream and plots:

1. cumulative revenue (unconstrained wins, as expected),
2. demographic parity gap over time (Fair-LinUCB closes it,
   unconstrained LinUCB widens it),
3. per-group mean price at the end of the run.

Designed to be copy-paste-runnable and to produce the "fairness gap
closes while regret modestly rises" plot referenced in the essay.
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from fair_pricing_bandit import (
    FairLinUCB,
    LinUCB,
    PricingSimulator,
    demographic_parity_gap,
)


HORIZON = 4000
SEED = 7
PRICE_LADDER = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)


def build_sim(seed: int) -> PricingSimulator:
    return PricingSimulator(
        n_users=2500,
        group_dist=(0.5, 0.5),
        wtp_by_group=(25.0, 55.0),
        price_ladder=PRICE_LADDER,
        wtp_std=6.0,
        price_sensitivity=0.12,
        context_dim=5,
        seed=seed,
    )


def run_linucb(sim: PricingSimulator, horizon: int) -> Dict[str, np.ndarray]:
    policy = LinUCB(
        n_arms=sim.n_arms,
        context_dim=sim.context_dim,
        alpha=1.0,
        ridge=1.0,
        seed=SEED,
    )
    revenue: List[float] = []
    prices: List[float] = []
    groups: List[int] = []
    dp_gap: List[float] = []
    for _ in range(horizon):
        uid = sim.sample_user()
        ctx = sim.context_for(uid)
        arm = policy.select_arm(ctx)
        step = sim.step(arm=arm, user_id=uid)
        policy.update(ctx, arm, step.revenue)
        revenue.append(step.revenue)
        prices.append(step.price)
        groups.append(step.group)
        if (len(prices)) % 50 == 0:
            dp_gap.append(demographic_parity_gap(prices, groups))
    return {
        "revenue": np.asarray(revenue),
        "cum_revenue": np.cumsum(revenue),
        "prices": np.asarray(prices),
        "groups": np.asarray(groups),
        "dp_gap": np.asarray(dp_gap),
    }


def run_fair_linucb(
    sim: PricingSimulator, horizon: int, epsilon: float
) -> Dict[str, np.ndarray]:
    policy = FairLinUCB(
        n_arms=sim.n_arms,
        context_dim=sim.context_dim,
        price_ladder=sim.price_ladder,
        alpha=1.0,
        ridge=1.0,
        epsilon=epsilon,
        temperature=5.0,
        warmup=2 * sim.n_arms,
        seed=SEED,
    )
    revenue: List[float] = []
    prices: List[float] = []
    groups: List[int] = []
    dp_gap: List[float] = []
    for _ in range(horizon):
        uid = sim.sample_user()
        ctx = sim.context_for(uid)
        group = sim.group_for(uid)
        arm = policy.select_arm(ctx, group)
        step = sim.step(arm=arm, user_id=uid)
        policy.update(ctx, arm, step.revenue, group)
        revenue.append(step.revenue)
        prices.append(step.price)
        groups.append(step.group)
        if (len(prices)) % 50 == 0:
            dp_gap.append(demographic_parity_gap(prices, groups))
    return {
        "revenue": np.asarray(revenue),
        "cum_revenue": np.cumsum(revenue),
        "prices": np.asarray(prices),
        "groups": np.asarray(groups),
        "dp_gap": np.asarray(dp_gap),
    }


def main(output_path: str = "fair_vs_unfair.png") -> None:
    sim_u = build_sim(SEED)
    sim_f = build_sim(SEED)  # identical stream for a clean comparison

    print("running unconstrained LinUCB...")
    unfair = run_linucb(sim_u, HORIZON)
    print("running Fair-LinUCB (epsilon = 4.0)...")
    fair = run_fair_linucb(sim_f, HORIZON, epsilon=4.0)

    u_groups = unfair["groups"]
    f_groups = fair["groups"]
    u_prices = unfair["prices"]
    f_prices = fair["prices"]

    u_per_group = {int(g): float(u_prices[u_groups == g].mean()) for g in np.unique(u_groups)}
    f_per_group = {int(g): float(f_prices[f_groups == g].mean()) for g in np.unique(f_groups)}

    print()
    print(f"unconstrained LinUCB :  cum revenue = {unfair['cum_revenue'][-1]:10.2f}")
    print(f"                       per-group mean prices = {u_per_group}")
    print(f"                       DP gap (final window) = {unfair['dp_gap'][-1]:.3f}")
    print(f"Fair-LinUCB         :  cum revenue = {fair['cum_revenue'][-1]:10.2f}")
    print(f"                       per-group mean prices = {f_per_group}")
    print(f"                       DP gap (final window) = {fair['dp_gap'][-1]:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(unfair["cum_revenue"], label="LinUCB (unconstrained)", color="#b5651d")
    axes[0].plot(fair["cum_revenue"], label="Fair-LinUCB", color="#1e3a5f")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Cumulative revenue")
    axes[0].set_title("Revenue trajectory")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    xs = np.arange(len(unfair["dp_gap"])) * 50
    axes[1].plot(xs, unfair["dp_gap"], label="LinUCB", color="#b5651d")
    axes[1].plot(xs, fair["dp_gap"], label="Fair-LinUCB", color="#1e3a5f")
    axes[1].axhline(4.0, color="gray", linestyle="--", label="epsilon = 4")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Demographic parity gap")
    axes[1].set_title("Fairness gap over time")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    labels = [f"group {g}" for g in sorted(u_per_group)]
    u_vals = [u_per_group[g] for g in sorted(u_per_group)]
    f_vals = [f_per_group[g] for g in sorted(f_per_group)]
    width = 0.35
    idx = np.arange(len(labels))
    axes[2].bar(idx - width / 2, u_vals, width, label="LinUCB", color="#b5651d")
    axes[2].bar(idx + width / 2, f_vals, width, label="Fair-LinUCB", color="#1e3a5f")
    axes[2].set_xticks(idx)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Mean price offered")
    axes[2].set_title("Per-group mean price")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.abspath(output_path)
    plt.savefig(out, dpi=140)
    print(f"\nsaved figure -> {out}")


if __name__ == "__main__":
    main()
