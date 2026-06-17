"""
Deflated Sharpe Ratio (Bailey & López de Prado 2014).

Corrects naive Sharpe ratio for:
    1. Multiple-testing bias (we tried N strategies, chose the best)
    2. Non-normality (skewness, kurtosis)
    3. Finite-sample variance of the estimator
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy import stats


_EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class DSRResult:
    sharpe_annualized: float
    deflated_sharpe_statistic: float
    p_value: float
    skewness: float
    excess_kurtosis: float
    expected_max_sharpe: float       # annualized
    is_significant: bool

    @property
    def confidence_pct(self) -> float:
        return 100.0 * (1.0 - self.p_value)


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    annualization: float = 252.0,
    benchmark_sharpe: float = 0.0,
) -> DSRResult:
    """
    Compute the Deflated Sharpe Ratio statistic and p-value.

    Test: H0 = "the observed Sharpe is no better than what you'd get
                by picking the best of N random strategies."
    Reject (p < 0.05) → genuine alpha.
    """
    returns = np.asarray(returns, dtype=float)

    if returns.ndim != 1:
        raise ValueError("returns must be 1D")
    n = len(returns)
    if n < 30:
        raise ValueError(f"Need at least 30 observations, got {n}")

    mean = float(returns.mean())
    std = float(returns.std(ddof=1))
    if std < 1e-12:
        raise ValueError("returns has zero variance")

    sr_periodic = mean / std            # Sharpe at the periodicity of `returns`
    sr_annual = sr_periodic * sqrt(annualization)

    skew = float(stats.skew(returns))
    excess_kurt = float(stats.kurtosis(returns, fisher=True))  # 0 for normal

    # Expected maximum Sharpe of N independent random strategies.
    # Standard result: order statistic of N standard normals, scaled by
    # the asymptotic std of the Sharpe estimator (~ 1/sqrt(T)) under H0.
    if n_trials < 2:
        expected_max_periodic = 0.0
    else:
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        z_term = (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2
        expected_max_periodic = z_term / sqrt(n)

    benchmark_periodic = benchmark_sharpe / sqrt(annualization)
    threshold = expected_max_periodic + benchmark_periodic

    # PSR variance factor (Lo 2002, with kurtosis correction).
    # Note: γ_4/4 - 1/4 with γ_4 = excess_kurt + 3
    #     → (excess_kurt + 2) / 4
    psr_var_factor = (
        1.0
        - skew * sr_periodic
        + (excess_kurt + 2.0) / 4.0 * sr_periodic ** 2
    )
    psr_var_factor = max(psr_var_factor, 1e-12)

    # z-statistic
    dsr_z = (sr_periodic - threshold) * sqrt((n - 1) / psr_var_factor)
    p_value = float(1.0 - stats.norm.cdf(dsr_z))

    return DSRResult(
        sharpe_annualized=float(sr_annual),
        deflated_sharpe_statistic=float(dsr_z),
        p_value=p_value,
        skewness=skew,
        excess_kurtosis=excess_kurt,
        expected_max_sharpe=float(expected_max_periodic * sqrt(annualization)),
        is_significant=bool(p_value < 0.05),
    )
