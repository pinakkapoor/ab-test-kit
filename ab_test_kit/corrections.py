"""
multiple comparison corrections

when you test 10 metrics in one experiment, the chance of at least
one false positive goes from 5% to ~40%. these methods control for that.
"""

import numpy as np


def bonferroni(p_values, alpha=0.05):
    """
    bonferroni correction: divide alpha by number of tests.
    very conservative but simple.
    """
    n = len(p_values)
    adjusted_alpha = alpha / n

    results = []
    for i, p in enumerate(p_values):
        results.append({
            'original_p': p,
            'adjusted_alpha': adjusted_alpha,
            'significant': p < adjusted_alpha,
        })

    return results


def holm_bonferroni(p_values, alpha=0.05):
    """
    holm-bonferroni: step-down procedure, less conservative than bonferroni.
    sort p-values, compare each to alpha / (n - rank + 1).

    uniformly more powerful than bonferroni — strictly better,
    so there's no reason to use plain bonferroni over this.
    """
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])

    results = [None] * n
    rejected_so_far = True

    for rank, (orig_idx, p) in enumerate(indexed):
        adjusted_alpha = alpha / (n - rank)

        # once we fail to reject, all subsequent tests also fail
        if not rejected_so_far or p >= adjusted_alpha:
            rejected_so_far = False

        results[orig_idx] = {
            'original_p': p,
            'rank': rank + 1,
            'adjusted_alpha': adjusted_alpha,
            'significant': rejected_so_far and p < adjusted_alpha,
        }

    return results


def benjamini_hochberg(p_values, alpha=0.05):
    """
    benjamini-hochberg: controls false discovery rate (FDR) instead of
    family-wise error rate. less conservative, appropriate when you
    care about the proportion of false positives among rejections
    rather than the probability of any false positive.
    """
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])

    results = [None] * n
    max_rejected_rank = 0

    for rank, (orig_idx, p) in enumerate(indexed, 1):
        threshold = alpha * rank / n
        if p <= threshold:
            max_rejected_rank = rank

    for rank, (orig_idx, p) in enumerate(indexed, 1):
        results[orig_idx] = {
            'original_p': p,
            'rank': rank,
            'bh_threshold': alpha * rank / n,
            'significant': rank <= max_rejected_rank,
        }

    return results
