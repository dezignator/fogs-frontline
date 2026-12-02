"""
FOGS-FRONTLINE — benign industrial traffic generator.

Emits a time-series of packet rate for a baseline period. Attack injection
is handled by ``src/data_generation/attack_simulator.py`` which composes with
this generator to produce the composite traffic shown in Figure 4.

Public API
----------
``TrafficGenerator(config)``
``generate(duration_s, rate_pps)``      → TrafficSample
``overlay_attack(sample, attack_curve)``→ TrafficSample
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

LOGGER = logging.getLogger("fogs.simulation.traffic")


# ---------------------------------------------------------------------------
@dataclass
class TrafficSample:
    timestamps_ms: np.ndarray
    volume: np.ndarray             # packets per second, normalised for plotting
    label: str = "benign"

    def __len__(self) -> int:
        return len(self.timestamps_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamps_ms": self.timestamps_ms.tolist(),
            "volume": self.volume.tolist(),
            "label": self.label,
        }


# ---------------------------------------------------------------------------
class TrafficGenerator:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        tg = config.get("simulation", {}).get("traffic_generator", {})
        self.benign_rate = float(tg.get("benign_rate_pps", 1000))
        self.burstiness = float(tg.get("burstiness", 1.4))
        self.seed = int(config.get("experiment", {}).get("seed", 42))

    # ------------------------------------------------------------------
    def generate(
        self,
        duration_s: float = 3600.0,
        rate_pps: float | None = None,
        sample_ms: int = 100,
        unit: str = "seconds",
    ) -> TrafficSample:
        """Generate a realistic benign baseline.

        Background traffic is a *bursty* Poisson process: we draw from a
        Gamma-Poisson mixture so the variance exceeds the mean (over-dispersed),
        matching real industrial traffic.
        """
        base = rate_pps if rate_pps is not None else self.benign_rate
        rng = np.random.default_rng(self.seed)

        duration_ms = duration_s * 1000 if unit == "seconds" else duration_s
        n_samples = int(duration_ms / sample_ms)
        timestamps = np.arange(n_samples, dtype=np.float64) * sample_ms

        # Gamma-Poisson overdispersion
        shape = self.burstiness
        scale = base / shape
        lam = rng.gamma(shape=shape, scale=scale, size=n_samples)
        volume = rng.poisson(lam).astype(np.float64)

        # slow seasonal drift — 5-minute period
        t = np.linspace(0, 2 * np.pi, n_samples)
        seasonal = 1.0 + 0.08 * np.sin(t * 0.1)
        volume *= seasonal

        # normalise to manuscript plotting convention (0.0002–0.0012)
        if volume.max() > 0:
            volume = volume / volume.max() * 0.00045

        LOGGER.info(
            "Generated benign traffic: %d samples, mean=%.6f pps",
            n_samples, float(volume.mean()),
        )
        return TrafficSample(timestamps_ms=timestamps, volume=volume, label="benign")

    # ------------------------------------------------------------------
    def overlay_attack(
        self,
        baseline: TrafficSample,
        attack_timestamps_ms: np.ndarray,
        attack_volume: np.ndarray,
        label: str,
    ) -> TrafficSample:
        """Add an attack curve on top of the baseline (per-sample)."""
        if len(attack_timestamps_ms) != len(baseline):
            # Resample the attack curve onto the baseline timeline
            attack_volume = np.interp(
                baseline.timestamps_ms, attack_timestamps_ms, attack_volume
            )
        composite = baseline.volume + attack_volume
        LOGGER.info(
            "Overlaid attack %r: peak=%.6f, mean=%.6f",
            label, float(composite.max()), float(composite.mean()),
        )
        return TrafficSample(
            timestamps_ms=baseline.timestamps_ms,
            volume=composite,
            label=label,
        )


# ---------------------------------------------------------------------------
def to_dataframe(samples: Sequence[TrafficSample]):
    """Utility: multiple TrafficSample → single DataFrame for plotting."""
    import pandas as pd

    frames = []
    for s in samples:
        frames.append(
            pd.DataFrame({
                "timestamp_ms": s.timestamps_ms,
                "volume": s.volume,
                "label": s.label,
            })
        )
    return pd.concat(frames, ignore_index=True)
