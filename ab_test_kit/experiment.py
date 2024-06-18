"""
main experiment class — run statistical analysis on A/B test data
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy import stats


@dataclass
class ExperimentResult:
    metric_type: str
    control_mean: float
    treatment_mean: float
    absolute_effect: float
    relative_effect: float
    p_value: float
    confidence_interval: tuple
    is_significant: bool
    alpha: float
    control_n: int
    treatment_n: int
    test_method: str

    def print_summary(self):
        sig = "YES" if self.is_significant else "NO"
        print(f"\n=== A/B Test Results ===")
        print(f"control:    {self.control_mean:.4f} (n={self.control_n:,})")
        print(f"treatment:  {self.treatment_mean:.4f} (n={self.treatment_n:,})")
        print(f"effect:     {self.absolute_effect:+.4f} ({self.relative_effect:+.2%})")
        print(f"p-value:    {self.p_value:.6f}")
        print(f"95% CI:     [{self.confidence_interval[0]:+.4f}, {self.confidence_interval[1]:+.4f}]")
        print(f"significant at α={self.alpha}: {sig}")
        print(f"method:     {self.test_method}")


class Experiment:
    def __init__(self, control, treatment, metric_type='continuous',
                 alpha=0.05):
        self.control = np.array(control, dtype=float)
        self.treatment = np.array(treatment, dtype=float)
        self.metric_type = metric_type
        self.alpha = alpha

    def analyze(self, method='auto') -> ExperimentResult:
        """
        run the appropriate statistical test.

        method:
          'auto' — choose based on metric_type
          'ttest' — Welch's t-test
          'mannwhitney' — non-parametric
          'proportion' — z-test for proportions
          'bootstrap' — bootstrap confidence interval
        """
        if method == 'auto':
            if self.metric_type == 'binary':
                method = 'proportion'
            else:
                method = 'ttest'

        if method == 'ttest':
            return self._welch_ttest()
        elif method == 'proportion':
            return self._proportion_test()
        elif method == 'mannwhitney':
            return self._mann_whitney()
        elif method == 'bootstrap':
            return self._bootstrap_test()
        else:
            raise ValueError(f"unknown method: {method}")

    def _welch_ttest(self) -> ExperimentResult:
        """Welch's t-test (doesn't assume equal variances)"""
        stat, p_value = stats.ttest_ind(self.treatment, self.control, equal_var=False)

        control_mean = self.control.mean()
        treatment_mean = self.treatment.mean()
        effect = treatment_mean - control_mean

        # confidence interval for the difference
        se = np.sqrt(
            self.control.var(ddof=1) / len(self.control) +
            self.treatment.var(ddof=1) / len(self.treatment)
        )
        df = self._welch_df()
        t_crit = stats.t.ppf(1 - self.alpha / 2, df)
        ci = (effect - t_crit * se, effect + t_crit * se)

        return ExperimentResult(
            metric_type=self.metric_type,
            control_mean=control_mean,
            treatment_mean=treatment_mean,
            absolute_effect=effect,
            relative_effect=effect / control_mean if control_mean != 0 else 0,
            p_value=p_value,
            confidence_interval=ci,
            is_significant=p_value < self.alpha,
            alpha=self.alpha,
            control_n=len(self.control),
            treatment_n=len(self.treatment),
            test_method="Welch's t-test",
        )

    def _proportion_test(self) -> ExperimentResult:
        """z-test for proportions (binary metrics like conversion rate)"""
        n_c = len(self.control)
        n_t = len(self.treatment)
        p_c = self.control.mean()
        p_t = self.treatment.mean()

        # pooled proportion
        p_pool = (self.control.sum() + self.treatment.sum()) / (n_c + n_t)

        se = np.sqrt(p_pool * (1 - p_pool) * (1/n_c + 1/n_t))
        if se == 0:
            z = 0
            p_value = 1.0
        else:
            z = (p_t - p_c) / se
            p_value = 2 * (1 - stats.norm.cdf(abs(z)))

        # CI for the difference
        se_ci = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
        z_crit = stats.norm.ppf(1 - self.alpha / 2)
        effect = p_t - p_c
        ci = (effect - z_crit * se_ci, effect + z_crit * se_ci)

        return ExperimentResult(
            metric_type='binary',
            control_mean=p_c,
            treatment_mean=p_t,
            absolute_effect=effect,
            relative_effect=effect / p_c if p_c != 0 else 0,
            p_value=p_value,
            confidence_interval=ci,
            is_significant=p_value < self.alpha,
            alpha=self.alpha,
            control_n=n_c,
            treatment_n=n_t,
            test_method="z-test for proportions",
        )

    def _mann_whitney(self) -> ExperimentResult:
        """non-parametric test — use when data is heavily skewed"""
        stat, p_value = stats.mannwhitneyu(
            self.treatment, self.control, alternative='two-sided'
        )

        control_mean = self.control.mean()
        treatment_mean = self.treatment.mean()
        effect = treatment_mean - control_mean

        # bootstrap CI since mann-whitney doesn't give one directly
        ci = self._bootstrap_ci(n_bootstrap=5000)

        return ExperimentResult(
            metric_type=self.metric_type,
            control_mean=control_mean,
            treatment_mean=treatment_mean,
            absolute_effect=effect,
            relative_effect=effect / control_mean if control_mean != 0 else 0,
            p_value=p_value,
            confidence_interval=ci,
            is_significant=p_value < self.alpha,
            alpha=self.alpha,
            control_n=len(self.control),
            treatment_n=len(self.treatment),
            test_method="Mann-Whitney U",
        )

    def _bootstrap_test(self, n_bootstrap=10000) -> ExperimentResult:
        """bootstrap test — fully non-parametric"""
        observed_diff = self.treatment.mean() - self.control.mean()
        ci = self._bootstrap_ci(n_bootstrap)

        # bootstrap p-value: how often does the null produce this extreme a result?
        combined = np.concatenate([self.control, self.treatment])
        n_c = len(self.control)
        count_extreme = 0

        for _ in range(n_bootstrap):
            np.random.shuffle(combined)
            boot_diff = combined[n_c:].mean() - combined[:n_c].mean()
            if abs(boot_diff) >= abs(observed_diff):
                count_extreme += 1

        p_value = count_extreme / n_bootstrap

        return ExperimentResult(
            metric_type=self.metric_type,
            control_mean=self.control.mean(),
            treatment_mean=self.treatment.mean(),
            absolute_effect=observed_diff,
            relative_effect=observed_diff / self.control.mean() if self.control.mean() != 0 else 0,
            p_value=p_value,
            confidence_interval=ci,
            is_significant=p_value < self.alpha,
            alpha=self.alpha,
            control_n=len(self.control),
            treatment_n=len(self.treatment),
            test_method=f"Bootstrap ({n_bootstrap} iterations)",
        )

    def _bootstrap_ci(self, n_bootstrap=5000):
        """compute bootstrap confidence interval for the mean difference"""
        diffs = []
        for _ in range(n_bootstrap):
            boot_c = np.random.choice(self.control, size=len(self.control), replace=True)
            boot_t = np.random.choice(self.treatment, size=len(self.treatment), replace=True)
            diffs.append(boot_t.mean() - boot_c.mean())

        lower = np.percentile(diffs, 100 * self.alpha / 2)
        upper = np.percentile(diffs, 100 * (1 - self.alpha / 2))
        return (lower, upper)

    def _welch_df(self):
        """Welch-Satterthwaite degrees of freedom"""
        s1 = self.control.var(ddof=1)
        s2 = self.treatment.var(ddof=1)
        n1 = len(self.control)
        n2 = len(self.treatment)

        num = (s1/n1 + s2/n2) ** 2
        den = (s1/n1)**2 / (n1 - 1) + (s2/n2)**2 / (n2 - 1)
        return num / den if den > 0 else min(n1, n2) - 1
