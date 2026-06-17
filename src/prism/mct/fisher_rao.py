"""
Fisher-Rao curvature indicator (MCT component 1).

Mathematical foundation:
    For a parametric distribution family p(x; θ), the Fisher information matrix is:
        g_{ij}(θ) = E[∂_i log p · ∂_j log p]

    This g defines a Riemannian metric on the parameter manifold (the Fisher-Rao
    metric). Near a critical phase transition, the manifold's curvature diverges
    — this is the statistical-mechanical "susceptibility divergence" of Ruppeiner
    geometry, applied to financial time series.

    Computing scalar curvature requires Christoffel symbols and the Riemann tensor
    — numerically unstable for noisy data. We use the LOG-DETERMINANT of the
    Fisher matrix as a robust proxy:
        κ_FR_proxy(t) = log|det(g_ij(θ_t))| - median(log|det(g)| over lookback)

    log|det(g)| is the information geometric volume element. Its sharp changes
    track manifold curvature changes (Ricci-like behavior) without requiring
    higher derivatives.

Distribution choice:
    Student's t with parameters (μ, σ, ν) captures:
        - Location shifts (μ)
        - Volatility changes (σ)
        - Tail-thickness changes (ν) — critical for crisis detection

    Pre-crisis markets show tail fattening BEFORE volatility spikes,
    so ν is where the early signal lives.

References:
    Ruppeiner, G. (1995). "Riemannian geometry in thermodynamic fluctuation theory"
    Brody, D. & Hughston, L. (2009). "Geometrisation of statistical mechanics"
    Brigant, A. & Puechmorel, S. (2023). "Information geometry for time series"
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class FisherRaoConfig:
    """Configuration for Fisher-Rao curvature computation."""

    window: int = 500  # Number of returns in rolling fit
    lookback_for_median: int = 200  # Window for normalization baseline
    min_df: float = 2.5  # Minimum degrees of freedom (stability)
    max_df: float = 50.0  # Maximum degrees of freedom


@dataclass
class FisherRaoOutput:
    """Single computation result."""

    log_det_fisher: float  # Raw log-det
    kappa_fr: float  # Normalized curvature proxy (Z-like)
    mu: float
    sigma: float
    df: float


class FisherRaoCurvature:
    """
    Streaming Fisher-Rao curvature indicator.

    Usage:
        >>> indicator = FisherRaoCurvature()
        >>> for returns_window in rolling_windows(returns, size=500):
        ...     output = indicator.compute(returns_window)
        ...     print(output.kappa_fr)
    """

    def __init__(self, config: FisherRaoConfig | None = None):
        self.config = config or FisherRaoConfig()
        self._log_det_history: deque[float] = deque(
            maxlen=self.config.lookback_for_median
        )

    # ---- public API ----

    def compute(self, returns: np.ndarray) -> FisherRaoOutput:
        """Compute the Fisher-Rao curvature proxy for a window of returns."""
        if len(returns) < 30:
            raise ValueError(f"Need at least 30 returns, got {len(returns)}")

        # Take only the last `window` returns
        x = np.asarray(returns[-self.config.window :], dtype=float)

        # 1. Fit Student's t via MLE
        mu, sigma, df = self._fit_student_t(x)

        # 2. Compute Fisher information matrix (observed information)
        fisher = self._observed_fisher_matrix(x, mu, sigma, df)

        # 3. Log-determinant as curvature proxy
        sign, log_det = np.linalg.slogdet(fisher)
        if sign <= 0:
            # Degenerate matrix; use a fallback signal
            log_det = -np.inf if sign == 0 else float(log_det)

        self._log_det_history.append(float(log_det))

        # 4. Normalize against rolling median
        if len(self._log_det_history) < 20:
            kappa = 0.0
        else:
            history = np.array(self._log_det_history)
            median = np.median(history)
            mad = np.median(np.abs(history - median)) + 1e-9
            kappa = (log_det - median) / mad  # Robust z-like score

        return FisherRaoOutput(
            log_det_fisher=float(log_det),
            kappa_fr=float(kappa),
            mu=float(mu),
            sigma=float(sigma),
            df=float(df),
        )

    def reset(self) -> None:
        """Clear history (e.g. between symbols)."""
        self._log_det_history.clear()

    # ---- internals ----

    def _fit_student_t(self, x: np.ndarray) -> tuple[float, float, float]:
        """
        Fit Student's t-distribution via MLE with stable bounds.

        Returns (mu, sigma, df). df is clipped to [min_df, max_df].
        """
        # Initial guess via moments
        mu0 = float(np.mean(x))
        sigma0 = float(np.std(x, ddof=1))
        df0 = 10.0

        def neg_log_likelihood(params: np.ndarray) -> float:
            mu, log_sigma, log_df_shifted = params
            sigma = np.exp(log_sigma)
            # df = min_df + exp(log_df_shifted), so df > min_df always
            df = self.config.min_df + np.exp(log_df_shifted)
            if df > self.config.max_df:
                return 1e10
            ll = stats.t.logpdf(x, df=df, loc=mu, scale=sigma).sum()
            return -ll

        x0 = np.array(
            [mu0, np.log(sigma0 + 1e-9), np.log(df0 - self.config.min_df + 1e-9)]
        )
        result = optimize.minimize(
            neg_log_likelihood,
            x0,
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 500},
        )
        mu, log_sigma, log_df_shifted = result.x
        sigma = float(np.exp(log_sigma))
        df = float(self.config.min_df + np.exp(log_df_shifted))
        df = float(np.clip(df, self.config.min_df, self.config.max_df))
        return float(mu), sigma, df

    def _observed_fisher_matrix(
        self, x: np.ndarray, mu: float, sigma: float, df: float
    ) -> np.ndarray:
        """
        Compute observed Fisher information matrix at (mu, sigma, df).

        Observed Fisher = -Hessian of log-likelihood at MLE.
        We use numerical differentiation (central differences) for stability.
        """
        eps = 1e-5

        def neg_ll(params: np.ndarray) -> float:
            m, s, d = params
            if s <= 0 or d <= self.config.min_df:
                return 1e10
            return -stats.t.logpdf(x, df=d, loc=m, scale=s).sum()

        params = np.array([mu, sigma, df])
        n = len(params)
        hess = np.zeros((n, n))
        f0 = neg_ll(params)

        # Central difference Hessian
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    h = max(eps * abs(params[i]), eps)
                    p_plus = params.copy()
                    p_plus[i] += h
                    p_minus = params.copy()
                    p_minus[i] -= h
                    hess[i, i] = (neg_ll(p_plus) - 2 * f0 + neg_ll(p_minus)) / (h * h)
                else:
                    hi = max(eps * abs(params[i]), eps)
                    hj = max(eps * abs(params[j]), eps)
                    p_pp = params.copy()
                    p_pp[i] += hi
                    p_pp[j] += hj
                    p_pm = params.copy()
                    p_pm[i] += hi
                    p_pm[j] -= hj
                    p_mp = params.copy()
                    p_mp[i] -= hi
                    p_mp[j] += hj
                    p_mm = params.copy()
                    p_mm[i] -= hi
                    p_mm[j] -= hj
                    hess[i, j] = (
                        neg_ll(p_pp) - neg_ll(p_pm) - neg_ll(p_mp) + neg_ll(p_mm)
                    ) / (4 * hi * hj)
                    hess[j, i] = hess[i, j]

        # Observed Fisher = Hessian of negative log-likelihood
        # Ensure symmetric positive definite (regularize if needed)
        fisher = (hess + hess.T) / 2
        # Add small ridge for numerical stability
        fisher = fisher + 1e-9 * np.eye(n)
        return fisher
