"""Offline audit over a synthetic pricing log."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fair_pricing_bandit import audit_log


def _fake_log(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, size=n)
    # Group 1 is systematically charged more.
    price = np.where(group == 0, rng.normal(30, 3, size=n), rng.normal(55, 3, size=n))
    wtp = np.where(group == 0, 35.0, 60.0)
    converted = rng.random(size=n) < 0.5
    return pd.DataFrame(
        {
            "group": group,
            "price": price,
            "converted": converted,
            "wtp": wtp,
        }
    )


def test_audit_flags_positive_dp_gap() -> None:
    df = _fake_log(n=600, seed=1)
    report = audit_log(
        df, sensitive_col="group", price_col="price", outcome_col="converted"
    )
    assert report.demographic_parity_gap > 15.0
    assert report.n_rows == len(df)
    assert set(report.groups.keys()) == {0, 1}
    # Equal opportunity was skipped without wtp/eligibility.
    assert report.equal_opportunity_gap is None
    assert "equal_opportunity" in report.notes


def test_audit_computes_equal_opportunity_from_wtp() -> None:
    df = _fake_log(n=600, seed=2)
    report = audit_log(
        df,
        sensitive_col="group",
        price_col="price",
        outcome_col="converted",
        wtp_col="wtp",
    )
    assert report.equal_opportunity_gap is not None
    assert 0.0 <= report.equal_opportunity_gap <= 1.0


def test_audit_raises_on_missing_columns() -> None:
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(KeyError):
        audit_log(df, sensitive_col="a", price_col="missing", outcome_col="also_missing")


def test_audit_report_str_renders() -> None:
    df = _fake_log(n=200, seed=3)
    report = audit_log(
        df, sensitive_col="group", price_col="price", outcome_col="converted"
    )
    text = str(report)
    assert "audit report" in text.lower()
    assert "demographic parity" in text.lower()
