"""
power analysis and sample size calculation

answers the question: "how many users do i need per group?"
"""

import numpy as np
from scipy import stats


def required_sample_size(baseline_rate=None, mde=None,
                         baseline_mean=None, baseline_std=None,
                         relative_mde=None,
                         alpha=0.05, power=0.80, two_sided=True):
    """
    calculate required sample size per group.

    for binary metrics (conversion rates):
        provide baseline_rate and mde (absolute minimum detectable effect)

    for continuous metrics (revenue, session time):
        provide baseline_mean, baseline_std, and either mde or relative_mde

    alpha: significance level (default 0.05)
    power: statistical power (default 0.80)
    """
    z_alpha = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    z_beta = stats.norm.ppf(power)

    if baseline_rate is not None:
        # binary metric
        if mde is None:
            raise ValueError("need mde for binary metrics")

        p1 = baseline_rate
        p2 = baseline_rate + mde
        pooled_var = p1 * (1 - p1) + p2 * (1 - p2)

        n = ((z_alpha + z_beta) ** 2 * pooled_var) / (mde ** 2)

    elif baseline_mean is not None and baseline_std is not None:
        # continuous metric
        if mde is None and relative_mde is not None:
            mde = baseline_mean * relative_mde

        if mde is None:
            raise ValueError("need mde or relative_mde for continuous metrics")

        n = 2 * ((z_alpha + z_beta) * baseline_std / mde) ** 2

    else:
        raise ValueError("provide either baseline_rate or baseline_mean + baseline_std")

    return int(np.ceil(n))


def power_curve(baseline_rate=None, mde_range=None,
                baseline_mean=None, baseline_std=None,
                alpha=0.05, sample_sizes=None):
    """
    compute power for different sample sizes and effect sizes.
    useful for visualizing the tradeoff.
    """
    if sample_sizes is None:
        sample_sizes = [100, 500, 1000, 5000, 10000, 50000, 100000]

    if mde_range is None:
        if baseline_rate is not None:
            mde_range = [0.001, 0.005, 0.01, 0.02, 0.05]
        else:
            mde_range = [0.01, 0.02, 0.05, 0.10, 0.20]  # relative

    results = []
    for n in sample_sizes:
        for mde in mde_range:
            if baseline_rate is not None:
                p1 = baseline_rate
                p2 = baseline_rate + mde
                se = np.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
            else:
                abs_mde = baseline_mean * mde if baseline_mean else mde
                se = baseline_std * np.sqrt(2 / n) if baseline_std else 1

            z_alpha = stats.norm.ppf(1 - alpha / 2)

            if se > 0:
                abs_mde_val = mde if baseline_rate else (baseline_mean * mde if baseline_mean else mde)
                z_effect = abs_mde_val / se
                power = 1 - stats.norm.cdf(z_alpha - z_effect)
            else:
                power = 1.0

            results.append({
                'sample_size': n,
                'mde': mde,
                'power': power,
            })

    return results
