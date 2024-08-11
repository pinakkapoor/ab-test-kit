"""
CUPED (Controlled-experiment Using Pre-Experiment Data)

variance reduction technique that uses pre-experiment period data
as a covariate. can reduce required sample size by 30-50%.

the idea: if a user spent $100 last month and $105 this month during
the experiment, the delta ($5) is more informative than the raw $105.
CUPED formalizes this using regression adjustment.

reference: Deng et al. (2013) "Improving the Sensitivity of Online
Controlled Experiments by Utilizing Pre-Experiment Data"
"""

import numpy as np


def cuped_adjustment(metric, covariate):
    """
    apply CUPED adjustment to reduce variance.

    metric: post-experiment metric values (what you're measuring)
    covariate: pre-experiment values for the same users (prior period data)

    returns: adjusted metric values with lower variance

    the optimal adjustment is:
        Y_adjusted = Y - theta * (X - E[X])
    where:
        theta = Cov(Y, X) / Var(X)
    """
    metric = np.array(metric, dtype=float)
    covariate = np.array(covariate, dtype=float)

    if len(metric) != len(covariate):
        raise ValueError("metric and covariate must have the same length")

    # compute optimal theta
    cov = np.cov(metric, covariate)[0, 1]
    var_x = np.var(covariate, ddof=1)

    if var_x == 0:
        # covariate has no variance, can't adjust
        return metric

    theta = cov / var_x

    # adjust
    adjusted = metric - theta * (covariate - np.mean(covariate))

    return adjusted


def cuped_variance_reduction(metric, covariate):
    """
    compute how much variance CUPED will reduce.

    returns:
        reduction_pct: percentage variance reduction
        original_var: variance of raw metric
        adjusted_var: variance after CUPED adjustment
    """
    adjusted = cuped_adjustment(metric, covariate)

    original_var = np.var(metric, ddof=1)
    adjusted_var = np.var(adjusted, ddof=1)

    if original_var == 0:
        return {
            'reduction_pct': 0,
            'original_var': 0,
            'adjusted_var': 0,
            'correlation': 0,
        }

    reduction = 1 - adjusted_var / original_var
    correlation = np.corrcoef(metric, covariate)[0, 1]

    return {
        'reduction_pct': reduction * 100,
        'original_var': original_var,
        'adjusted_var': adjusted_var,
        'correlation': correlation,
    }
