"""Lightweight helpers for building and serialising pricing logs.

These utilities are convenience only: nothing in the core policies or
fairness metrics depends on them. They exist because readers of the
companion essay often want to take the simulator output, persist it,
and reopen it in pandas or their favourite analysis tool.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable, List

import numpy as np
import pandas as pd

from fair_pricing_bandit.simulator import StepResult


def steps_to_dataframe(steps: Iterable[StepResult]) -> pd.DataFrame:
    """Materialise a sequence of :class:`StepResult` into a dataframe."""
    rows: List[dict] = []
    for s in steps:
        row = asdict(s)
        ctx = row.pop("context")
        for i, v in enumerate(ctx):
            row[f"ctx_{i}"] = float(v)
        rows.append(row)
    if not rows:
        return pd.DataFrame(
            columns=[
                "user_id",
                "group",
                "wtp",
                "price",
                "arm",
                "converted",
                "revenue",
            ]
        )
    return pd.DataFrame(rows)


def cumulative_reward(steps: Iterable[StepResult]) -> np.ndarray:
    """Cumulative revenue trajectory."""
    r = np.array([s.revenue for s in steps], dtype=float)
    return np.cumsum(r)


def cumulative_regret(
    steps: Iterable[StepResult],
    oracle_rewards: Iterable[float],
) -> np.ndarray:
    """Cumulative expected regret against a provided oracle-reward sequence."""
    rewards = np.array([s.revenue for s in steps], dtype=float)
    oracle = np.asarray(list(oracle_rewards), dtype=float)
    if rewards.shape != oracle.shape:
        raise ValueError("rewards and oracle_rewards must align")
    return np.cumsum(oracle - rewards)
