"""Fairness metric definitions are correct on hand-built inputs."""

from __future__ import annotations

import numpy as np
import pytest

from fair_pricing_bandit import (
    demographic_parity_gap,
    equal_opportunity_gap,
    individual_fairness_violation,
    price_gini,
)


def test_dp_gap_zero_for_identical_distributions() -> None:
    rng = np.random.default_rng(0)
    prices = rng.uniform(10.0, 100.0, size=500)
    groups = rng.integers(0, 2, size=500)
    # Force group means to match by sharing the price vector twice.
    common_prices = np.concatenate([prices, prices])
    common_groups = np.concatenate([np.zeros(500, dtype=int), np.ones(500, dtype=int)])
    assert demographic_parity_gap(common_prices, common_groups) == pytest.approx(0.0)


def test_dp_gap_positive_when_groups_differ() -> None:
    prices = np.concatenate([np.full(100, 20.0), np.full(100, 60.0)])
    groups = np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)])
    assert demographic_parity_gap(prices, groups) == pytest.approx(40.0)


def test_dp_gap_single_group_is_zero() -> None:
    assert demographic_parity_gap([10, 12, 15], [0, 0, 0]) == 0.0


def test_equal_opportunity_zero_for_identical_rates() -> None:
    # Both groups: 50% conversion among eligible users.
    prices = np.array([20.0] * 10)
    groups = np.array([0] * 5 + [1] * 5)
    convs = np.array([True, False, True, False, True, True, False, True, False, True])
    eligible = np.ones(10, dtype=bool)
    gap = equal_opportunity_gap(prices, groups, convs, positives_mask=eligible)
    # 3/5 vs 3/5
    assert gap == pytest.approx(0.0)


def test_equal_opportunity_positive_when_groups_differ() -> None:
    prices = np.array([20.0] * 10)
    groups = np.array([0] * 5 + [1] * 5)
    convs = np.array([True] * 5 + [False] * 5)
    eligible = np.ones(10, dtype=bool)
    gap = equal_opportunity_gap(prices, groups, convs, positives_mask=eligible)
    assert gap == pytest.approx(1.0)


def test_equal_opportunity_from_wtp() -> None:
    # Eligible = wtp >= price; both groups wtp >= price, 50/50 conversion.
    prices = np.array([20.0] * 4)
    groups = np.array([0, 0, 1, 1])
    wtp = np.array([30.0, 30.0, 30.0, 30.0])
    convs = np.array([True, False, True, False])
    gap = equal_opportunity_gap(prices, groups, convs, wtp=wtp)
    assert gap == pytest.approx(0.0)


def test_equal_opportunity_requires_a_positive_set() -> None:
    with pytest.raises(ValueError):
        equal_opportunity_gap([10.0], [0], [True])


def test_individual_fairness_zero_when_prices_uniform() -> None:
    rng = np.random.default_rng(0)
    contexts = rng.normal(size=(200, 5))
    prices = np.full(200, 30.0)
    viol = individual_fairness_violation(
        contexts, prices, threshold=1.0, lipschitz=10.0, sample_pairs=500
    )
    assert viol == 0.0


def test_individual_fairness_detects_dispersed_prices() -> None:
    rng = np.random.default_rng(0)
    contexts = rng.normal(scale=0.05, size=(200, 5))  # all very similar
    prices = rng.uniform(10.0, 80.0, size=200)  # wildly different
    viol = individual_fairness_violation(
        contexts, prices, threshold=1.0, lipschitz=5.0, sample_pairs=1000
    )
    assert viol > 0.3


def test_price_gini_bounds() -> None:
    uniform = np.full(100, 50.0)
    assert price_gini(uniform) == pytest.approx(0.0)
    extreme = np.array([0.0] * 99 + [100.0])
    # Near 1 for maximally concentrated distribution.
    assert price_gini(extreme) > 0.9


def test_price_gini_rejects_negative_values() -> None:
    with pytest.raises(ValueError):
        price_gini([-1.0, 2.0, 3.0])
