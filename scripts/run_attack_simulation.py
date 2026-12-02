"""
FOGS-FRONTLINE — attack-traffic simulation entry point.

Produces the traffic curves shown in Figures 4 and 5 of the manuscript and
writes a scenario timeline as a JSON artefact for auditing.

Usage
-----
    python scripts/run_attack_simulation.py
    python scripts/run_attack_simulation.py --scenario reconnaissance,DoS,exploits
    python scripts/run_attack_simulation.py --duration 3600 --sample-ms 50
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generation.attack_simulator import AttackSimulator, figure4_annotations
from src.simulation.traffic_generator import TrafficGenerator
from src.visualization.plots import plot_traffic_volume_over_time

LOGGER = logging.getLogger("fogs.run_attack_sim")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FOGS-FRONTLINE attack simulation")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--scenario", default="reconnaissance,DoS")
    parser.add_argument("--duration", type=float, default=15000.0, help="Duration in ms")
    parser.add_argument("--sample-ms", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("results/figures/traffic_volume_over_time.png"))
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )

    scenarios = [s.strip() for s in args.scenario.split(",") if s.strip()]
    LOGGER.info("Rendering scenarios: %s", scenarios)

    simulator = AttackSimulator(config)
    curves = simulator.compose_scenarios(
        scenarios, duration_ms=args.duration, sample_ms=args.sample_ms
    )

    # Compose onto a benign baseline
    tg = TrafficGenerator(config)
    baseline = tg.generate(duration_s=args.duration, sample_ms=int(args.sample_ms))
    for name, curve in curves.items():
        composite = tg.overlay_attack(
            baseline, curve.timestamps_ms, curve.volume, label=name
        )
        LOGGER.info(
            "Scenario %r: peak=%.6f mean=%.6f",
            name, float(composite.volume.max()), float(composite.volume.mean()),
        )

    # For Figure 4, use the canonical two-curve layout
    if {"reconnaissance", "DoS"}.issubset(scenarios):
        fig4 = simulator.figure4_scenario()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_traffic_volume_over_time(
            fig4["reconnaissance"].timestamps_ms, fig4["reconnaissance"].volume,
            fig4["DoS"].timestamps_ms, fig4["DoS"].volume,
            annotations=figure4_annotations(),
            path=args.output,
        )
        LOGGER.info("Figure 4 written to %s", args.output)

    # Persist a JSON timeline for auditing
    timeline_path = Path("results/tables/attack_timeline.json")
    timeline_path.parent.mkdir(parents=True, exist_ok=True)
    timeline = {
        "duration_ms": args.duration,
        "sample_ms": args.sample_ms,
        "scenarios": scenarios,
        "curves": {
            name: {
                "peak_volume": float(c.volume.max()),
                "mean_volume": float(c.volume.mean()),
                "colour": c.colour,
            }
            for name, c in curves.items()
        },
    }
    timeline_path.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    LOGGER.info("Timeline written to %s", timeline_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
