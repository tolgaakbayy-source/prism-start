"""
MCT Tensor combiner v2 — robust two-layer combiner.

Two failure modes to defend against:
    1. Single-component extreme: one indicator is screaming, others quiet
       (e.g. SVB had W_2 = +3.96, κ_FR = +0.05).
       Mahalanobis under-weights this if covariance is heavy-tailed.

    2. Joint anomaly: many indicators slightly elevated together
       (e.g. before a slow-building structural breakdown).
       Max-component misses this; Mahalanobis catches it.

Solution: compute BOTH and take the max.

    final_score = max(mahalanobis_distance, max(|normalized_component_i|))

Plus: winsorize the history used for covariance estimation so the
covariance matrix isn't distorted by historical outliers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np


Regime = Literal["calm", "elevated", "critical"]


@dataclass
class TensorOutput:
    score: float                   # Final combined score (max of below)
    score_mahalanobis: float       # Joint anomaly distance
    score_max_component: float     # Largest individual component (abs value)
    regime: Regime
    confidence: float
    components: np.ndarray         # Raw component values (for diagnostics)
    triggered_by: str              # "mahalanobis" or "max_component" or "neither"


class MCTTensor:
    """
    Robust online combiner with two-layer detection.

    History used for covariance estimation is winsorized to [-clip, +clip]
    so extreme historical events don't distort the baseline.
    The signal itself is computed on RAW (unclipped) values.
    """

    def __init__(
        self,
        n_components: int,
        history_size: int = 2000,
        ridge: float = 1e-3,
        warmup_observations: int = 30,
        refit_every: int = 200,
        winsorize_clip_for_covariance: float = 8.0,
        calm_threshold: float = 2.0,
        critical_threshold: float = 3.5,
    ):
        self.n = n_components
        self.history: deque[np.ndarray] = deque(maxlen=history_size)
        self.ridge = ridge
        self.warmup = warmup_observations
        self.refit_every = refit_every
        self.clip = winsorize_clip_for_covariance
        self.calm_threshold = calm_threshold
        self.critical_threshold = critical_threshold

        self._cov_inv = None
        self._mean = None
        self._obs_since_refit = 0

    def add(self, components):
        components = np.asarray(components, dtype=float)
        if components.shape != (self.n,):
            raise ValueError(
                f"Expected shape ({self.n},), got {components.shape}"
            )
        clipped = np.clip(components, -self.clip, self.clip)
        self.history.append(clipped)
        self._obs_since_refit += 1

        if len(self.history) >= self.warmup and (
            self._cov_inv is None or self._obs_since_refit >= self.refit_every
        ):
            self._refit()

    def _refit(self):
        X = np.vstack(self.history)
        self._mean = X.mean(axis=0)
        cov = np.cov(X, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov = cov + self.ridge * np.eye(self.n)
        try:
            self._cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            self._cov_inv = np.linalg.pinv(cov)
        self._obs_since_refit = 0

    def score(self, components):
        components = np.asarray(components, dtype=float)
        max_comp = float(np.max(np.abs(components)))

        if self._cov_inv is None or self._mean is None:
            mahalanobis = 0.0
        else:
            d = components - self._mean
            sq = float(d @ self._cov_inv @ d)
            mahalanobis = float(np.sqrt(max(0.0, sq)))

        final = max(mahalanobis, max_comp)
        triggered_by = (
            "mahalanobis" if mahalanobis > max_comp else
            "max_component" if max_comp > 0 else
            "neither"
        )

        if final < self.calm_threshold:
            regime = "calm"
            conf = 1.0 - final / self.calm_threshold
        elif final < self.critical_threshold:
            regime = "elevated"
            conf = (final - self.calm_threshold) / (
                self.critical_threshold - self.calm_threshold
            )
        else:
            regime = "critical"
            conf = min(1.0, (final - self.critical_threshold) / 2.0)

        return TensorOutput(
            score=float(final),
            score_mahalanobis=float(mahalanobis),
            score_max_component=float(max_comp),
            regime=regime,
            confidence=float(np.clip(conf, 0.0, 1.0)),
            components=components,
            triggered_by=triggered_by,
        )

    def add_and_score(self, components):
        self.add(components)
        return self.score(components)
