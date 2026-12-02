"""
FOGS-FRONTLINE — Gaussian differential privacy with RDP accounting.

Implements the privacy layer described in the manuscript:

    * per-example gradient / update clipping to a fixed L2 norm ``C``
    * calibrated Gaussian noise ``σ = noise_multiplier × C``
    * Rényi Differential Privacy (RDP) accounting composed over rounds
    * conversion to (ε, δ)-DP via the standard RDP → DP conversion

The module is deliberately framework-agnostic: it accepts and returns a list
of NumPy arrays (the same flat representation used by Flower) so it can be
applied to Random Forest tree serialisations *or* MLP parameter vectors.

Public API
----------
``DifferentialPrivacy(config)``
    Instantiate from the ``privacy.differential_privacy`` sub-dictionary.
``privatise(params, client_id)``  → list[np.ndarray]
    Clip + noise a parameter list, then account for the round.
``clip_updates(params)``          → list[np.ndarray]
    Deterministic clipping only (no noise) — used for ablation runs.
``step()``
    Advance the privacy accountant by one round without clipping.
``current_epsilon()``             → float
``privacy_report()``              → dict
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

LOGGER = logging.getLogger("fogs.federated.dp")

# ---------------------------------------------------------------------------
# RDP → (ε, δ)-DP conversion
# ---------------------------------------------------------------------------
# Standard conversion from:
#   Mironov, "Rényi Differential Privacy" (CSF 2017), Theorem 21
#   Balle et al., "Hypothesis Testing Interpretations and Rényi DP" (AISTATS 2020)
_RDP_ALPHAS: tuple[float, ...] = (
    1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0,
    10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0,
)


def _compute_rdp(
    q: float, noise_multiplier: float, steps: int, orders: Sequence[float]
) -> np.ndarray:
    """RDP of ``steps`` compositions of the sampled Gaussian mechanism."""
    if noise_multiplier <= 0:
        return np.full(len(orders), np.inf)
    rdp = np.zeros_like(orders, dtype=np.float64)
    for i, alpha in enumerate(orders):
        if q == 1.0:
            # full-batch Gaussian mechanism
            rdp[i] = (alpha * steps) / (2.0 * noise_multiplier ** 2)
        else:
            # sampled Gaussian mechanism — closed form from Mironov Thm. 2
            rdp[i] = steps * _rdp_gaussian_sampled(q, noise_multiplier, alpha)
    return rdp


def _rdp_gaussian_sampled(q: float, sigma: float, alpha: float) -> float:
    """RDP of one step of the sampled Gaussian mechanism at order ``alpha``."""
    if sigma == 0:
        return math.inf
    try:
        a = math.log1p(q * q * (math.exp((alpha - 1) / sigma ** 2) - 1))
    except OverflowError:
        a = math.inf
    return a / (alpha - 1)


def _rdp_to_dp(
    rdp: np.ndarray, orders: Sequence[float], delta: float
) -> tuple[float, float]:
    """Convert an RDP curve to (ε, δ)-DP via the standard minimisation."""
    if delta <= 0 or delta >= 1:
        raise ValueError("delta must lie strictly in (0, 1).")
    best_eps = math.inf
    best_alpha = orders[0]
    for alpha, rdp_val in zip(orders, rdp, strict=True):
        eps = rdp_val - (math.log(delta) / (alpha - 1))
        if eps < best_eps:
            best_eps = eps
            best_alpha = alpha
    return float(best_eps), float(best_alpha)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
@dataclass
class PrivacyState:
    rounds: int = 0
    cumulative_rdp: np.ndarray = field(
        default_factory=lambda: np.zeros(len(_RDP_ALPHAS), dtype=np.float64)
    )
    total_examples: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "total_examples": self.total_examples,
        }


class DifferentialPrivacy:
    """Gaussian mechanism + RDP accountant for federated training."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.enabled: bool = bool(config.get("enabled", True))
        self.epsilon_target: float = float(config.get("epsilon", 1.0))
        self.delta: float = float(config.get("delta", 1e-5))
        self.max_grad_norm: float = float(config.get("max_grad_norm", 1.0))
        self.noise_multiplier: float = float(config.get("noise_multiplier", 1.1))
        self.accountant_kind: str = str(config.get("accountant", "rdp")).lower()
        self.per_sample_clipping: bool = bool(config.get("per_sample_clipping", True))

        if self.noise_multiplier <= 0 and self.enabled:
            raise ValueError("noise_multiplier must be > 0 when DP is enabled.")

        self.sampling_rate: float = 1.0  # set per round by the caller
        self._state = PrivacyState()
        self._rng = np.random.default_rng(42)
        LOGGER.info(
            "DifferentialPrivacy initialised: enabled=%s ε=%.3f δ=%.1e σ=%.2f C=%.2f",
            self.enabled, self.epsilon_target, self.delta,
            self.noise_multiplier, self.max_grad_norm,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def privatise(
        self,
        params: Sequence[np.ndarray],
        client_id: int = 0,
        sampling_rate: float = 1.0,
    ) -> list[np.ndarray]:
        """Clip every parameter array, add Gaussian noise, and step the accountant."""
        if not self.enabled:
            return [p.copy() for p in params]

        self.sampling_rate = float(np.clip(sampling_rate, 1e-6, 1.0))

        clipped = self._clip_list(params)
        noised = self._add_noise(clipped)
        self._state.rounds += 1

        # RDP accounting: one round of the sampled Gaussian mechanism
        step_rdp = _compute_rdp(
            q=self.sampling_rate,
            noise_multiplier=self.noise_multiplier,
            steps=1,
            orders=_RDP_ALPHAS,
        )
        self._state.cumulative_rdp += step_rdp

        eps, _ = _rdp_to_dp(self._state.cumulative_rdp, _RDP_ALPHAS, self.delta)
        LOGGER.debug(
            "DP: client=%d round=%d σ=%.2f C=%.2f ε=%.3f",
            client_id, self._state.rounds, self.noise_multiplier,
            self.max_grad_norm, eps,
        )
        return noised

    def clip_updates(
        self, params: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        """Deterministic clipping only (used for ablation, no noise, no accounting)."""
        return self._clip_list(params)

    def step(self, sampling_rate: float = 1.0) -> None:
        """Advance the accountant without touching parameters (server side)."""
        if not self.enabled:
            return
        self.sampling_rate = float(np.clip(sampling_rate, 1e-6, 1.0))
        self._state.rounds += 1
        self._state.cumulative_rdp += _compute_rdp(
            q=self.sampling_rate,
            noise_multiplier=self.noise_multiplier,
            steps=1,
            orders=_RDP_ALPHAS,
        )

    def current_epsilon(self) -> float:
        if not self.enabled:
            return math.inf
        eps, _ = _rdp_to_dp(self._state.cumulative_rdp, _RDP_ALPHAS, self.delta)
        return float(eps)

    def privacy_report(self) -> dict[str, Any]:
        eps, best_alpha = _rdp_to_dp(self._state.cumulative_rdp, _RDP_ALPHAS, self.delta)
        return {
            "enabled": self.enabled,
            "epsilon": float(eps),
            "delta": self.delta,
            "best_alpha": float(best_alpha),
            "rounds": self._state.rounds,
            "noise_multiplier": self.noise_multiplier,
            "max_grad_norm": self.max_grad_norm,
            "accountant": self.accountant_kind,
        }

    # ------------------------------------------------------------------
    # Clipping / noise primitives
    # ------------------------------------------------------------------
    def _clip_list(self, params: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Clip the *global* L2 norm of the parameter list to ``max_grad_norm``."""
        if not self.per_sample_clipping:
            return [p.copy() for p in params]
        # Per-Flower convention: parameters are a list of arrays. We treat the
        # concatenation as a single vector and rescale if its L2 norm exceeds C.
        flat_norm = math.sqrt(sum(float(np.sum(p.astype(np.float64) ** 2)) for p in params))
        if flat_norm <= self.max_grad_norm or flat_norm == 0.0:
            return [p.copy() for p in params]
        scale = self.max_grad_norm / flat_norm
        return [(p.astype(np.float64) * scale).astype(p.dtype) for p in params]

    def _add_noise(self, params: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Add N(0, (σ·C)²) noise independently to every element."""
        sigma = self.noise_multiplier * self.max_grad_norm
        out = []
        for p in params:
            noise = self._rng.normal(0.0, sigma, size=p.shape).astype(np.float64)
            out.append((p.astype(np.float64) + noise).astype(p.dtype))
        return out

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._state = PrivacyState()
