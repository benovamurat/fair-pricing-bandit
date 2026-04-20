"""Fair Pricing Bandit.

Contextual-bandit dynamic pricing with fairness constraints.

Companion code for the essay:
    https://productphilosophy.com/articles/dynamic-pricing-contextual-bandits-fairness

Author: Murat Ova <murat@productphilosophy.com>
License: MIT (c) 2026 Murat Ova
"""

from fair_pricing_bandit.audit import AuditReport, audit_log
from fair_pricing_bandit.fairness import (
    demographic_parity_gap,
    equal_opportunity_gap,
    individual_fairness_violation,
    price_gini,
)
from fair_pricing_bandit.policies.fair_linucb import FairLinUCB
from fair_pricing_bandit.policies.lagrangian import LagrangianFairBandit
from fair_pricing_bandit.policies.linucb import LinUCB
from fair_pricing_bandit.policies.thompson import LinearTS
from fair_pricing_bandit.simulator import PricingSimulator, StepResult

__version__ = "0.1.0"

__all__ = [
    "AuditReport",
    "FairLinUCB",
    "LagrangianFairBandit",
    "LinUCB",
    "LinearTS",
    "PricingSimulator",
    "StepResult",
    "__version__",
    "audit_log",
    "demographic_parity_gap",
    "equal_opportunity_gap",
    "individual_fairness_violation",
    "price_gini",
]
