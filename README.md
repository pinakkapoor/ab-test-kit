# ab-test-kit

most experimentation tools are either $50K/year SaaS or academic packages that assume you have a PhD in statistics. this is for analysts who run A/B tests and want correct answers without the overhead.

covers the full experiment lifecycle: power analysis → monitoring → post-hoc analysis.

## install

```
pip install -e .
```

## quick start

```python
from ab_test_kit import Experiment

# define your experiment
exp = Experiment(
    control=control_df['metric'],
    treatment=treatment_df['metric'],
    metric_type='continuous',  # or 'binary'
)

# run analysis
result = exp.analyze()
result.print_summary()
```

## what's included

### pre-experiment
- **power analysis** — sample size calculator that accounts for variance, baseline rate, and minimum detectable effect
- supports both continuous metrics (revenue, session time) and binary metrics (conversion rate)

### during experiment
- **sequential testing** — O'Brien-Fleming group sequential boundaries so you can peek at results without inflating false positives
- **guardrail monitoring** — check that key metrics (latency, error rate) aren't degraded

### post-experiment
- **frequentist analysis** — t-tests, proportion tests, with confidence intervals
- **CUPED** — variance reduction using pre-experiment data (can cut required sample size by 30-50%)
- **multiple comparison correction** — Bonferroni and Holm-Bonferroni for testing multiple metrics
- **bootstrap confidence intervals** — non-parametric alternative when distributional assumptions don't hold

## examples

```python
# power analysis: how many users do i need?
from ab_test_kit.power import required_sample_size

n = required_sample_size(
    baseline_rate=0.05,    # 5% current conversion
    mde=0.005,             # want to detect a 0.5pp lift
    alpha=0.05,
    power=0.80,
)
print(f"need {n:,} users per group")

# CUPED variance reduction
from ab_test_kit.cuped import cuped_adjustment

adjusted = cuped_adjustment(
    metric=post_experiment_values,
    covariate=pre_experiment_values,
)
# adjusted values have lower variance → more statistical power
```

## why not just use scipy.stats.ttest_ind?

you can, and for simple tests it works fine. but real experimentation involves:
- knowing when you have enough data (power analysis)
- not fooling yourself by peeking early (sequential testing)
- accounting for multiple metrics (correction)
- reducing variance with pre-period data (CUPED)
- checking you haven't broken anything (guardrails)

this handles all of that in one place.
