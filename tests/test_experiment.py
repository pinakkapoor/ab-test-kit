"""
tests for experiment analysis
"""

import numpy as np
from ab_test_kit import Experiment
from ab_test_kit.power import required_sample_size
from ab_test_kit.cuped import cuped_adjustment, cuped_variance_reduction
from ab_test_kit.corrections import bonferroni, holm_bonferroni


def test_significant_continuous():
    """two groups with different means should be detected"""
    np.random.seed(42)
    control = np.random.normal(100, 20, size=5000)
    treatment = np.random.normal(105, 20, size=5000)

    exp = Experiment(control, treatment)
    result = exp.analyze()

    assert result.is_significant, f"p={result.p_value}, should be significant"
    assert result.absolute_effect > 0, "treatment should be higher"


def test_not_significant():
    """same distribution should not be significant"""
    np.random.seed(42)
    control = np.random.normal(100, 20, size=1000)
    treatment = np.random.normal(100, 20, size=1000)

    exp = Experiment(control, treatment)
    result = exp.analyze()

    # should not be significant most of the time
    # (5% chance it is by random chance, so this test is probabilistic)
    assert result.p_value > 0.01, f"p={result.p_value}, very unlikely under null"


def test_binary_metric():
    """proportion test for conversion rates"""
    np.random.seed(42)
    control = np.random.binomial(1, 0.05, size=10000)
    treatment = np.random.binomial(1, 0.06, size=10000)

    exp = Experiment(control, treatment, metric_type='binary')
    result = exp.analyze()

    assert result.test_method == "z-test for proportions"
    assert result.absolute_effect > 0


def test_power_analysis_binary():
    n = required_sample_size(baseline_rate=0.05, mde=0.01)
    assert 3000 < n < 10000, f"n={n} seems off for 5%→6% detection"


def test_power_analysis_continuous():
    n = required_sample_size(baseline_mean=100, baseline_std=20, mde=5)
    assert 200 < n < 500, f"n={n} seems off"


def test_cuped_reduces_variance():
    np.random.seed(42)
    n = 1000
    # correlated pre and post data
    pre = np.random.normal(100, 20, size=n)
    post = pre + np.random.normal(5, 10, size=n)  # correlated with pre

    result = cuped_variance_reduction(post, pre)
    assert result['reduction_pct'] > 20, f"expected >20% reduction, got {result['reduction_pct']:.1f}%"
    assert result['adjusted_var'] < result['original_var']


def test_holm_bonferroni():
    p_values = [0.01, 0.04, 0.03, 0.20]
    results = holm_bonferroni(p_values, alpha=0.05)

    # p=0.01 should be significant (compared to 0.05/4 = 0.0125)
    assert results[0]['significant']
    # p=0.20 should not be significant
    assert not results[3]['significant']


if __name__ == '__main__':
    test_significant_continuous()
    test_not_significant()
    test_binary_metric()
    test_power_analysis_binary()
    test_power_analysis_continuous()
    test_cuped_reduces_variance()
    test_holm_bonferroni()
    print("all tests passed")
