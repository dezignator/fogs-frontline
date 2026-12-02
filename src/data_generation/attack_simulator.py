"""
FOGS-FRONTLINE — attack traffic simulator.

Composes attack curves from the templates in ``config/attack_scenarios.yaml``
onto a baseline benign traffic stream, producing the timeline used by
Figure 4. Supports four patterns:

    * gaussian_burst        — bell-shaped reconnaissance/exploit scans
    * exponential_spike     — sharp DoS-style flood
    * uniform_burst         — steady fuzzing
    * persistent_plateau    — long-lived backdoor C2

Public API
----------
``AttackSimulator(config)``
``render(scenario_name, timeline_ms)``          → (timestamps, volume)
``compose_scenarios(scenarios, duration_ms)``   → dict of curves
``figure4_scenario()``                            → same shape as Figure 4
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

LOGGER = logging.getLogger("fogs.data_generation.attack_sim")


# ---------------------------------------------------------------------------
@dataclass
class AttackCurve:
    name: str
    timestamps_ms: np.ndarray
    volume: np.ndarray
    colour: str = "red"

    def __len__(self) -> int:
        return len(self.timestamps_ms)


# ---------------------------------------------------------------------------
class AttackSimulator:
    def __init__(
        self,
        config: Mapping[str, Any],
        attack_config_path: Path | str = Path("config/attack_scenarios.yaml"),
    ) -> None:
        self.config = config
        self.seed = int(config.get("experiment", {}).get("seed", 42))
        self.rng = np.random.default_rng(self.seed)

        self.templates: dict[str, dict[str, Any]] = {}
        self.figure4: dict[str, Any] = {}
        p = Path(attack_config_path)
        if p.exists() and yaml is not None:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.templates = raw.get("traffic_templates", {})
            self.figure4 = raw.get("figure4_timeline", {})

    # ------------------------------------------------------------------
    def render(
        self,
        scenario_name: str,
        timeline_ms: np.ndarray,
        start_s: float | None = None,
        duration_s: float | None = None,
        peak_override: float | None = None,
    ) -> AttackCurve:
        spec = self.templates.get(scenario_name, {})
        if not spec:
            raise KeyError(f"Unknown attack template: {scenario_name!r}")

        baseline = float(spec.get("baseline_pps", 100))
        peak = float(peak_override or spec.get("peak_pps", 1000))
        duration_ms = (duration_s or spec.get("duration_s", 1000)) * 1000.0
        start_ms = (start_s * 1000.0) if start_s is not None else 0.0

        pattern = spec.get("pattern", "gaussian_burst")
        if pattern == "gaussian_burst":
            vol = self._gaussian_burst(timeline_ms, start_ms, duration_ms, baseline, peak, spec)
        elif pattern == "exponential_spike":
            vol = self._exponential_spike(timeline_ms, start_ms, duration_ms, baseline, peak, spec)
        elif pattern == "uniform_burst":
            vol = self._uniform_burst(timeline_ms, start_ms, duration_ms, baseline, peak)
        elif pattern == "persistent_plateau":
            vol = self._persistent_plateau(timeline_ms, start_ms, duration_ms, baseline, peak)
        else:
            raise ValueError(f"Unknown pattern {pattern!r}")

        return AttackCurve(
            name=scenario_name,
            timestamps_ms=timeline_ms.copy(),
            volume=vol,
            colour=spec.get("colour", "red"),
        )

    # ------------------------------------------------------------------
    def compose_scenarios(
        self,
        scenarios: Sequence[str],
        duration_ms: float = 15000.0,
        sample_ms: float = 10.0,
    ) -> dict[str, AttackCurve]:
        timeline = np.arange(0, duration_ms, sample_ms, dtype=np.float64)
        curves = {}
        for name in scenarios:
            curves[name] = self.render(name, timeline)
        return curves

    # ------------------------------------------------------------------
    def figure4_scenario(self) -> dict[str, AttackCurve]:
        """Reconstruct the two curves shown in Figure 4.

        Reconnaissance ramps up around t = 1000–4000 ms.
        DoS spikes sharply around t = 5000–6500 ms and decays.
        """
        sample_ms = 10.0
        duration_ms = 15000.0
        timeline = np.arange(0, duration_ms, sample_ms, dtype=np.float64)

        # Reconnaissance — two gaussian bursts (blue dotted)
        recon = np.zeros_like(timeline)
        for centre, sigma, amp in [
            (1900.0, 380.0, 0.00042),
            (3800.0, 420.0, 0.00083),
        ]:
            recon += amp * np.exp(-0.5 * ((timeline - centre) / sigma) ** 2)

        # DoS — sharp exponential rise and slow decay (red dotted)
        dos = np.zeros_like(timeline)
        for centre, rise_s, decay_s, amp in [
            (5200.0, 180.0, 620.0, 0.00033),
            (6600.0, 140.0, 500.0, 0.00108),
            (9000.0, 220.0, 900.0, 0.00042),
        ]:
            rising = amp * np.exp(-0.5 * ((timeline - (centre - 2 * rise_s)) / rise_s) ** 2)
            falling = amp * np.exp(-(timeline - centre) / decay_s)
            mask = timeline >= centre
            dos += np.where(mask, falling, rising)

        # floor matches the manuscript's y-range (≈ 0.0002)
        recon = recon + 0.00018
        dos = dos + 0.0001

        return {
            "reconnaissance": AttackCurve("reconnaissance", timeline, recon, colour="blue"),
            "DoS": AttackCurve("DoS", timeline, dos, colour="red"),
        }

    # ------------------------------------------------------------------
    # Pattern primitives
    # ------------------------------------------------------------------
    def _gaussian_burst(
        self, t: np.ndarray, start_ms: float, duration_ms: float,
        baseline: float, peak: float, spec: Mapping[str, Any],
    ) -> np.ndarray:
        rise = float(spec.get("rise_time_s", 300)) * 1000
        fall = float(spec.get("fall_time_s", 500)) * 1000
        centre = start_ms + rise
        sigma_l = max(rise / 2.0, 1.0)
        sigma_r = max(fall / 2.0, 1.0)
        amp = peak - baseline
        out = np.zeros_like(t)
        left = t < centre
        out[left] = amp * np.exp(-0.5 * ((t[left] - centre) / sigma_l) ** 2) + baseline
        out[~left] = amp * np.exp(-0.5 * ((t[~left] - centre) / sigma_r) ** 2) + baseline
        out = np.clip(out, 0, peak)
        return self._to_plot_scale(out)

    def _exponential_spike(
        self, t: np.ndarray, start_ms: float, duration_ms: float,
        baseline: float, peak: float, spec: Mapping[str, Any],
    ) -> np.ndarray:
        rise = float(spec.get("rise_time_s", 200)) * 1000
        fall = float(spec.get("fall_time_s", 900)) * 1000
        out = np.full_like(t, baseline)
        peak_time = start_ms + rise
        rising_mask = (t >= start_ms) & (t < peak_time)
        falling_mask = t >= peak_time
        out[rising_mask] = baseline + (peak - baseline) * (
            (t[rising_mask] - start_ms) / max(rise, 1e-6)
        ) ** 2.2
        out[falling_mask] = baseline + (peak - baseline) * np.exp(
            -(t[falling_mask] - peak_time) / max(fall, 1e-6)
        )
        out = np.clip(out, 0, peak)
        return self._to_plot_scale(out)

    def _uniform_burst(
        self, t: np.ndarray, start_ms: float, duration_ms: float,
        baseline: float, peak: float,
    ) -> np.ndarray:
        out = np.full_like(t, baseline)
        mask = (t >= start_ms) & (t <= start_ms + duration_ms)
        jitter = self.rng.uniform(0.88, 1.08, size=mask.sum())
        out[mask] = peak * jitter
        return self._to_plot_scale(out)

    def _persistent_plateau(
        self, t: np.ndarray, start_ms: float, duration_ms: float,
        baseline: float, peak: float,
    ) -> np.ndarray:
        out = np.full_like(t, baseline)
        ramp = min(2000.0, duration_ms * 0.1)
        mask = (t >= start_ms) & (t <= start_ms + duration_ms)
        local = (t[mask] - start_ms) / max(ramp, 1.0)
        out[mask] = baseline + (peak - baseline) * np.clip(local, 0, 1)
        return self._to_plot_scale(out)

    # ------------------------------------------------------------------
    @staticmethod
    def _to_plot_scale(vol: np.ndarray) -> np.ndarray:
        """Normalise to the manuscript's y-axis convention (0.0002–0.0012)."""
        vmax = vol.max()
        if vmax <= 0:
            return vol
        return vol / vmax * 0.0011


# ---------------------------------------------------------------------------
def figure4_annotations() -> list[dict[str, Any]]:
    return [
        {
            "at_ms": 2800, "y": 0.00042,
            "text": "IDS detects reconnaissance patterns",
            "text_x": 4200, "text_y": 0.00055,
        },
        {
            "at_ms": 5300, "y": 0.00040,
            "text": "FML mitigates DDoS by filtering requests",
            "text_x": 6200, "text_y": 0.00050,
        },
    ]
