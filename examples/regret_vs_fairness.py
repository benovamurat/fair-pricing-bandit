"""Regret vs. fairness-violation trade-off for the Lagrangian bandit.

Sweeps the initial Lagrangian multiplier over a grid. For each value we
run a fixed horizon and record:

* cumulative regret versus the per-step oracle,
* final demographic parity gap.

The resulting scatter traces a Pareto frontier: larger lambda_init pushes
the constraint harder and trades revenue for fairness.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from fair_pricing_bandit import (
    LagrangianFairBandit,
    LinUCB,
    PricingSimulator,
    demographic_parity_gap,
)


HORIZON = 3000
SEED = 11
PRICE_LADDER = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)
LAMBDA_GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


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


def run_once(lambda_init: float) -> Tuple[float, float]:
    sim = build_sim(SEED)
    base = LinUCB(
        n_arms=sim.n_arms,
        context_dim=sim.context_dim,
        alpha=1.0,
        ridge=1.0,
        seed=SEED,
    )
    policy = LagrangianFairBandit(
        base_policy=base,
        price_ladder=sim.price_ladder,
        epsilon=3.0,
        lambda_init=lambda_init,
        # Freeze the multiplier so the sweep cleanly isolates the
        # effect of the penalty weight. Set step_size > 0 to let the
        # multiplier adapt at run time.
        step_size=1e-6,
    )

    revenue: List[float] = []
    prices: List[float] = []
    groups: List[int] = []
    oracle: List[float] = []

    for _ in range(HORIZON):
        uid = sim.sample_user()
        ctx = sim.context_for(uid)
        group = sim.group_for(uid)
        arm = policy.select_arm(ctx, group)
        step = sim.step(arm=arm, user_id=uid)
        policy.update(ctx, arm, step.revenue, group)
        revenue.append(step.revenue)
        prices.append(step.price)
        groups.append(step.group)
        oracle.append(sim.oracle_expected_revenue(uid))

    cum_regret = float(np.cumsum(np.asarray(oracle) - np.asarray(revenue))[-1])
    dp_gap = float(demographic_parity_gap(prices, groups))
    return cum_regret, dp_gap


def main(output_path: str = "regret_vs_fairness.png") -> None:
    results: List[Dict[str, float]] = []
    for lam in LAMBDA_GRID:
        regret, gap = run_once(lam)
        print(
            f"lambda_init = {lam:5.2f}   cumulative regret = {regret:10.2f}"
            f"   DP gap = {gap:.3f}"
        )
        results.append({"lambda": lam, "regret": regret, "gap": gap})

    lams = np.array([r["lambda"] for r in results])
    regrets = np.array([r["regret"] for r in results])
    gaps = np.array([r["gap"] for r in results])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(lams, regrets, marker="o", color="#b5651d", label="cumulative regret")
    ax.set_xlabel("lambda_init (initial Lagrangian multiplier)")
    ax.set_ylabel("cumulative regret")
    ax.set_title("Regret vs. constraint strength")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(lams, gaps, marker="s", color="#1e3a5f", label="DP gap")
    ax2.set_ylabel("final DP gap")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right")

    axes[1].scatter(gaps, regrets, c=lams, cmap="viridis", s=80)
    for lam, g, r in zip(lams, gaps, regrets):
        axes[1].annotate(f"{lam:g}", (g, r), textcoords="offset points", xytext=(6, 4))
    axes[1].set_xlabel("Final demographic parity gap")
    axes[1].set_ylabel("Cumulative regret")
    axes[1].set_title("Pareto frontier")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.abspath(output_path)
    plt.savefig(out, dpi=140)
    print(f"\nsaved figure -> {out}")


if __name__ == "__main__":
    main()
