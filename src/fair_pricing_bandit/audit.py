"""Offline fairness audit over a pricing log.

Given a dataframe with columns for sensitive group, price offered, and
conversion outcome (plus optional WTP / eligibility columns), produce a
compact :class:`AuditReport` summarising demographic parity, equal
opportunity, Gini, and per-group rollups.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from fair_pricing_bandit.fairness import (
    demographic_parity_gap,
    equal_opportunity_gap,
    price_gini,
)


@dataclass
class AuditReport:
    """Result of :func:`audit_log`."""

    n_rows: int
    groups: Dict[int, Dict[str, float]]
    demographic_parity_gap: float
    equal_opportunity_gap: Optional[float]
    gini: float
    notes: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_rows": self.n_rows,
            "groups": self.groups,
            "demographic_parity_gap": self.demographic_parity_gap,
            "equal_opportunity_gap": self.equal_opportunity_gap,
            "gini": self.gini,
            "notes": self.notes,
        }

    def __str__(self) -> str:  # pragma: no cover - presentation
        lines = [
            "Fair Pricing Bandit -- audit report",
            f"  rows:                     {self.n_rows}",
            f"  demographic parity gap:   {self.demographic_parity_gap:.4f}",
        ]
        if self.equal_opportunity_gap is not None:
            lines.append(
                f"  equal opportunity gap:    {self.equal_opportunity_gap:.4f}"
            )
        lines.append(f"  price gini:               {self.gini:.4f}")
        lines.append("  per-group rollup:")
        for gid, stats in sorted(self.groups.items()):
            lines.append(
                f"    group {gid}: n={int(stats['n']):>5}  "
                f"mean_price={stats['mean_price']:>7.2f}  "
                f"conv_rate={stats['conversion_rate']:.3f}"
            )
        for k, v in self.notes.items():
            lines.append(f"  note [{k}]: {v}")
        return "\n".join(lines)


def audit_log(
    log_df: pd.DataFrame,
    sensitive_col: str,
    price_col: str,
    outcome_col: str,
    eligibility_col: Optional[str] = None,
    wtp_col: Optional[str] = None,
) -> AuditReport:
    """Compute a fairness audit over a pricing log.

    Parameters
    ----------
    log_df:
        Pricing log. Must contain the named columns.
    sensitive_col:
        Column holding the group label (integer or categorical).
    price_col:
        Column holding the price offered.
    outcome_col:
        Column holding a boolean-castable conversion indicator.
    eligibility_col:
        Optional column of booleans used as the positive set for equal
        opportunity. Takes precedence over ``wtp_col``.
    wtp_col:
        Optional column of willingness-to-pay values; if given (and
        eligibility_col is not), the positive set is ``wtp >= price``.
    """
    for col in (sensitive_col, price_col, outcome_col):
        if col not in log_df.columns:
            raise KeyError(f"missing required column: {col}")

    df = log_df.copy()
    df[sensitive_col] = df[sensitive_col].astype("category").cat.codes
    groups = df[sensitive_col].to_numpy()
    prices = df[price_col].to_numpy(dtype=float)
    outcomes = df[outcome_col].astype(bool).to_numpy()

    dp = demographic_parity_gap(prices, groups)
    gini = price_gini(prices)

    eo: Optional[float] = None
    notes: Dict[str, str] = {}
    if eligibility_col is not None and eligibility_col in df.columns:
        eo = equal_opportunity_gap(
            prices,
            groups,
            outcomes,
            positives_mask=df[eligibility_col].astype(bool).to_numpy(),
        )
    elif wtp_col is not None and wtp_col in df.columns:
        eo = equal_opportunity_gap(
            prices,
            groups,
            outcomes,
            wtp=df[wtp_col].to_numpy(dtype=float),
        )
    else:
        notes["equal_opportunity"] = (
            "skipped: provide eligibility_col or wtp_col to compute"
        )

    by_group: Dict[int, Dict[str, float]] = {}
    for gid in np.unique(groups):
        mask = groups == gid
        by_group[int(gid)] = {
            "n": float(mask.sum()),
            "mean_price": float(prices[mask].mean()),
            "conversion_rate": float(outcomes[mask].mean()),
        }

    return AuditReport(
        n_rows=int(len(df)),
        groups=by_group,
        demographic_parity_gap=float(dp),
        equal_opportunity_gap=None if eo is None else float(eo),
        gini=float(gini),
        notes=notes,
    )
