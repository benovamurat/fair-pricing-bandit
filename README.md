# Fair Pricing Bandit

![license](https://img.shields.io/badge/license-MIT-green)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![status](https://img.shields.io/badge/status-beta-orange)
![tests](https://img.shields.io/badge/tests-pytest-informational)

Contextual-bandit dynamic pricing with demographic-parity, equal-opportunity,
and individual fairness constraints. Self-contained, reproducible, synthetic
data included.

## What is this?

A reference implementation of dynamic pricing as a contextual bandit across a
discretised price ladder, paired with three families of fairness constraints
that prevent the optimiser from drifting into group-conditional
price-discrimination. The package ships:

- `LinUCB` and `LinearTS` (Thompson Sampling) baselines,
- `FairLinUCB` — LinUCB with a demographic-parity projection on the arm-selection distribution,
- `LagrangianFairBandit` — a wrapper that penalises any base policy with `reward - lambda * fairness_violation`,
- offline audit (`audit_log`) for a pricing log,
- three fairness metrics: demographic parity, equal opportunity, individual fairness,
- a two-group synthetic pricing simulator with per-user willingness to pay.

## Why this exists

Unconstrained contextual bandits learn to charge different groups different
prices whenever they can infer willingness-to-pay from context. Revenue goes
up; trust goes down. The companion essay
[Fair Dynamic Pricing with Contextual Bandits](https://productphilosophy.com/articles/dynamic-pricing-contextual-bandits-fairness)
argues that fairness is not a tax on revenue but insurance against catastrophic
trust failure, and walks through the mechanics of imposing constraints that
preserve most of the revenue upside. This repository is the minimal code that
backs the claims in that essay: small enough to read in one sitting, large
enough to reproduce the headline "fairness gap closes while regret modestly
rises" plot.

## Install

```bash
git clone https://github.com/benovamurat/fair-pricing-bandit
cd fair-pricing-bandit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Requirements: Python 3.9+, numpy, scipy, pandas, scikit-learn, matplotlib.

## Quickstart

```python
from fair_pricing_bandit import (
    FairLinUCB,
    LinUCB,
    PricingSimulator,
    demographic_parity_gap,
)

sim = PricingSimulator(
    n_users=2500,
    group_dist=(0.5, 0.5),
    wtp_by_group=(25.0, 55.0),         # group 1 has higher willingness to pay
    price_ladder=(10, 20, 30, 40, 50, 60, 70, 80),
    seed=7,
)

# Unconstrained LinUCB: revenue-maximising, ignores fairness.
unfair = LinUCB(n_arms=sim.n_arms, context_dim=sim.context_dim, alpha=1.0)

# Fair-LinUCB: projects the arm distribution so per-group mean price stays
# within epsilon of the cross-group mean.
fair = FairLinUCB(
    n_arms=sim.n_arms,
    context_dim=sim.context_dim,
    price_ladder=sim.price_ladder,
    alpha=1.0,
    epsilon=4.0,
    temperature=5.0,
)

def run(policy, fair_aware: bool, horizon: int = 4000):
    prices, groups, revenue = [], [], []
    for _ in range(horizon):
        uid = sim.sample_user()
        ctx = sim.context_for(uid)
        group = sim.group_for(uid)
        arm = policy.select_arm(ctx, group) if fair_aware else policy.select_arm(ctx)
        step = sim.step(arm=arm, user_id=uid)
        if fair_aware:
            policy.update(ctx, arm, step.revenue, group)
        else:
            policy.update(ctx, arm, step.revenue)
        prices.append(step.price); groups.append(step.group); revenue.append(step.revenue)
    return prices, groups, sum(revenue)

up, ug, ur = run(unfair, fair_aware=False)
fp, fg, fr = run(fair,   fair_aware=True)

print(f"Unconstrained: revenue={ur:.0f}  DP gap={demographic_parity_gap(up, ug):.2f}")
print(f"Fair-LinUCB  : revenue={fr:.0f}  DP gap={demographic_parity_gap(fp, fg):.2f}")
```

On the default seed this prints roughly:

```
Unconstrained: revenue=77140  DP gap=11.03
Fair-LinUCB  : revenue=65910  DP gap=3.19
```

The fairness gap closes from 11.0 to 3.2 (a 71% reduction) while revenue gives
up 14.5%. The `examples/` directory ships fully worked scripts that produce
the plots referenced in the essay:

```bash
python examples/quickstart.py           # three-panel fair vs unfair comparison
python examples/regret_vs_fairness.py   # lambda sweep, Pareto frontier
```

## Method

### LinUCB update (baseline)

For each arm `a` (one discretised price) maintain the ridge regressor
`A_a <- lambda * I`, `b_a <- 0`. On observing context `x` and reward `r` from
pulling arm `a`:

```
A_a  <- A_a + x x^T
b_a  <- b_a + r * x
theta_a <- A_a^{-1} b_a
score_a(x) <- theta_a^T x + alpha * sqrt(x^T A_a^{-1} x)
```

Rank-one Sherman-Morrison keeps the per-step cost at `O(d^2)` with no
inversion.

### Fairness projection (Fair-LinUCB)

Given LinUCB scores `s`, form a temperature-softmax distribution `pi` over
arms. For the arriving group `g`, compute the running mean price offered to
`g` and the running mean price offered to everyone else. If the gap exceeds
`epsilon`, solve (via bisection over a scalar tilt parameter)

```
min_pi  KL(pi || pi_softmax)
s.t.    | E_pi[price] - mu_other(g) | <= epsilon
```

where the tilt is a multiplicative reweighting `pi_a * exp(-tau * price_a)`.
Sample an arm from the tilted distribution. The projection is "soft": the
policy still explores, but the arm-selection distribution is nudged toward
the feasibility set whenever demographic parity is at risk.

### Lagrangian relaxation

An alternative to hard projection: penalise the base policy's reward stream
with a running Lagrangian multiplier `lambda_t`:

```
reward_eff = reward - lambda_t * signed_violation(group, price)
lambda_{t+1} = max(0, lambda_t + eta * (gap_t - epsilon))
```

This keeps the base policy fairness-agnostic and lets the dual variable
auto-tune. Passing `step_size=0` freezes the multiplier at `lambda_init`,
which is useful for sweeping the regret vs fairness Pareto frontier.

## API

| Symbol | Purpose |
|---|---|
| `PricingSimulator(n_users, group_dist, wtp_by_group, price_ladder, ...)` | Synthetic two-group priced-offer environment with `step()` |
| `LinUCB(n_arms, context_dim, alpha, ridge)` | Disjoint-arm LinUCB baseline |
| `LinearTS(n_arms, context_dim, v, ridge)` | Contextual Thompson Sampling baseline |
| `FairLinUCB(n_arms, context_dim, price_ladder, epsilon, temperature, ...)` | LinUCB with a demographic-parity projection |
| `LagrangianFairBandit(base_policy, price_ladder, epsilon, lambda_init, step_size, update_fn)` | Dual-ascent fairness penalty wrapper |
| `demographic_parity_gap(prices, groups)` | Max per-group mean-price gap |
| `equal_opportunity_gap(prices, groups, conversions, positives_mask=..., wtp=...)` | Conversion-rate gap on the positive subset |
| `individual_fairness_violation(contexts, prices, threshold, lipschitz)` | Fraction of context-nearby pairs whose price gap exceeds `L * distance` |
| `price_gini(prices)` | Gini coefficient of the price distribution |
| `audit_log(df, sensitive_col, price_col, outcome_col, ...)` | Offline fairness audit returning an `AuditReport` |

## Results

On the default two-group simulator (seed 7, horizon 4000, `epsilon=4`):

| Policy | Cumulative revenue | Group 0 mean price | Group 1 mean price | DP gap |
|---|---:|---:|---:|---:|
| LinUCB (unconstrained) | 77,140 | 26.75 | 37.78 | 11.03 |
| Fair-LinUCB | 65,910 | 37.34 | 40.53 | 3.19 |

Lagrangian sweep (frozen `lambda_init`, `epsilon=3`, horizon 3000):

| `lambda_init` | Cumulative regret | Final DP gap |
|---:|---:|---:|
| 0 | 15,674 | 4.53 |
| 1 | 14,773 | 0.43 |
| 4 | 19,843 | 0.01 |
| 8 | 31,884 | 0.12 |

## Limitations

- **Fairness definition is a policy choice.** Demographic parity forbids *any*
  correlation between group and price, even where groups genuinely differ in
  context. Equal opportunity is weaker but requires a defensible positive-set
  definition. Pick the one that matches your regulatory and ethical posture;
  the code will enforce whichever you pick but cannot choose for you.
- **Stationarity assumption.** Both LinUCB and LinearTS assume a stationary
  demand function. For non-stationary markets, add exponential discounting to
  `A` and `b` or periodically reset.
- **Latent groups.** The audit requires observed group labels. If your
  sensitive attribute is latent (inferred from zip code, device, behaviour),
  the audit can only bound the disparity along the proxies you supply.
- **No counterfactual evaluation.** The library reports regret against the
  simulator's oracle. Applying this to a real log requires off-policy
  evaluation (e.g. IPS or doubly-robust estimators) that are not included here.
- **Ladder discretisation.** Finer ladders improve revenue but increase the
  sample complexity per arm. For production use consider continuous-arm
  variants (e.g. CKB or Gaussian-process bandits).

## References

1. Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. *WWW 2010*, 661-670.
2. Agrawal, S., & Goyal, N. (2013). Thompson Sampling for contextual bandits with linear payoffs. *ICML 2013*, 127-135.
3. Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS 2016*, 3315-3323.
4. Dwork, C., Hardt, M., Pitassi, T., Reingold, O., & Zemel, R. (2012). Fairness through awareness. *ITCS 2012*, 214-226.
5. Joseph, M., Kearns, M., Morgenstern, J., & Roth, A. (2016). Fairness in learning: classic and contextual bandits. *NeurIPS 2016*, 325-333.

### BibTeX

```bibtex
@inproceedings{li2010contextual,
  title={A contextual-bandit approach to personalized news article recommendation},
  author={Li, Lihong and Chu, Wei and Langford, John and Schapire, Robert E.},
  booktitle={Proceedings of the 19th international conference on World Wide Web},
  pages={661--670},
  year={2010}
}

@inproceedings{agrawal2013thompson,
  title={Thompson Sampling for contextual bandits with linear payoffs},
  author={Agrawal, Shipra and Goyal, Navin},
  booktitle={International Conference on Machine Learning},
  pages={127--135},
  year={2013}
}

@inproceedings{hardt2016equality,
  title={Equality of opportunity in supervised learning},
  author={Hardt, Moritz and Price, Eric and Srebro, Nathan},
  booktitle={Advances in Neural Information Processing Systems},
  volume={29},
  pages={3315--3323},
  year={2016}
}

@inproceedings{dwork2012fairness,
  title={Fairness through awareness},
  author={Dwork, Cynthia and Hardt, Moritz and Pitassi, Toniann and Reingold, Omer and Zemel, Richard},
  booktitle={Proceedings of the 3rd Innovations in Theoretical Computer Science Conference},
  pages={214--226},
  year={2012}
}

@inproceedings{joseph2016fair,
  title={Fairness in learning: Classic and contextual bandits},
  author={Joseph, Matthew and Kearns, Michael and Morgenstern, Jamie and Roth, Aaron},
  booktitle={Advances in Neural Information Processing Systems},
  volume={29},
  pages={325--333},
  year={2016}
}
```

## License

MIT. Copyright (c) 2026 Murat Ova.

Companion to [productphilosophy.com](https://productphilosophy.com).
