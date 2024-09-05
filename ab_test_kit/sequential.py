"""
group sequential testing with O'Brien-Fleming boundaries

lets you peek at experiment results without inflating your false positive rate.
most teams peek at results daily — without sequential testing, this inflates
your effective alpha from 5% to 20%+.
"""

import numpy as np
from scipy import stats


def obrien_fleming_boundary(n_looks, alpha=0.05):
    """
    compute O'Brien-Fleming spending function boundaries.

    these start very conservative (hard to reject early) and get
    less strict as you collect more data. conservative early peeks
    preserve most of your alpha for the final analysis.

    returns list of z-score boundaries for each look.
    """
    information_fractions = np.linspace(1/n_looks, 1.0, n_looks)

    boundaries = []
    for t in information_fractions:
        # O'Brien-Fleming: z_boundary = z_alpha / sqrt(t)
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_boundary = z_alpha / np.sqrt(t)
        boundaries.append({
            'look': len(boundaries) + 1,
            'information_fraction': t,
            'z_boundary': z_boundary,
            'p_boundary': 2 * (1 - stats.norm.cdf(z_boundary)),
        })

    return boundaries


def check_sequential(control, treatment, look_number, total_looks, alpha=0.05):
    """
    check if an experiment can be stopped at this interim look.

    returns a dict with:
      - z_stat: observed test statistic
      - z_boundary: the boundary for this look
      - can_reject: whether we can reject H0
      - recommendation: 'continue', 'reject', or 'final'
    """
    boundaries = obrien_fleming_boundary(total_looks, alpha)

    if look_number > total_looks or look_number < 1:
        raise ValueError(f"look_number must be 1-{total_looks}")

    boundary = boundaries[look_number - 1]

    # compute z-statistic
    control = np.array(control, dtype=float)
    treatment = np.array(treatment, dtype=float)

    diff = treatment.mean() - control.mean()
    se = np.sqrt(control.var(ddof=1) / len(control) + treatment.var(ddof=1) / len(treatment))

    z_stat = diff / se if se > 0 else 0

    can_reject = abs(z_stat) >= boundary['z_boundary']

    if look_number == total_looks:
        recommendation = 'reject' if can_reject else 'fail to reject (final look)'
    elif can_reject:
        recommendation = 'reject (early stopping)'
    else:
        recommendation = 'continue'

    return {
        'look': look_number,
        'z_stat': z_stat,
        'z_boundary': boundary['z_boundary'],
        'p_value': 2 * (1 - stats.norm.cdf(abs(z_stat))),
        'p_boundary': boundary['p_boundary'],
        'can_reject': can_reject,
        'recommendation': recommendation,
        'control_n': len(control),
        'treatment_n': len(treatment),
    }
