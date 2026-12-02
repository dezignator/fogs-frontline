"""
FOGS-FRONTLINE — star-topology network simulator.

Provides realistic network behaviour for the federated loop without needing
a real LAN: latency, bandwidth throttling, packet loss and per-link state.
The aggregator and clients talk through this class instead of directly.

Public API
----------
``NetworkSimulator(config)``
``add_link(from_id, to_id, latency_ms, bandwidth_mbps, loss_rate)``
``transmit(payload_bytes, src, dst)``  → TransmissionResult
``stats()``                             → dict
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

LOGGER = logging.getLogger("fogs.simulation.network")


# ---------------------------------------------------------------------------
@dataclass
class Link:
    src: int
    dst: int
    latency_ms: float
    bandwidth_mbps: float
    loss_rate: float
    bytes_transferred: int = 0
    transmissions: int = 0
    losses: int = 0

    def transfer_time_s(self, payload_bytes: int) -> float:
        return (payload_bytes * 8) / (self.bandwidth_mbps * 1e6)


@dataclass
class TransmissionResult:
    delivered: bool
    payload_bytes: int
    latency_ms: float
    wall_s: float
    dropped_reason: str | None = None


# ---------------------------------------------------------------------------
class NetworkSimulator:
    """Emulates a star topology with realistic per-link behaviour."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        net = config.get("hardware", {}).get("network", {})
        topo = config.get("hardware", {}).get("network_topology", {})
        self.latency_range = net.get("wan_latency_ms", [20, 150])
        self.bandwidth_mbps = float(net.get("lan_bandwidth_mbps", 1000))
        self.loss_rate = float(net.get("packet_loss", 0.001))
        self.topo = topo.get("type", "star")
        self.seed = int(config.get("experiment", {}).get("seed", 42))
        self.rng = random.Random(self.seed)

        self.links: dict[tuple[int, int], Link] = {}

    # ------------------------------------------------------------------
    def add_link(
        self,
        from_id: int,
        to_id: int,
        latency_ms: float | None = None,
        bandwidth_mbps: float | None = None,
        loss_rate: float | None = None,
    ) -> None:
        lat = latency_ms if latency_ms is not None else self.rng.uniform(*self.latency_range)
        bw = bandwidth_mbps or self.bandwidth_mbps
        loss = loss_rate if loss_rate is not None else self.loss_rate
        self.links[(from_id, to_id)] = Link(from_id, to_id, lat, bw, loss)

    # ------------------------------------------------------------------
    def transmit(self, payload_bytes: int, src: int, dst: int) -> TransmissionResult:
        link = self.links.get((src, dst))
        if link is None:
            LOGGER.warning("No link %d → %d; treating as local (zero cost)", src, dst)
            return TransmissionResult(True, payload_bytes, 0.0, 0.0)

        link.transmissions += 1
        if self.rng.random() < link.loss_rate:
            link.losses += 1
            return TransmissionResult(
                False, payload_bytes, link.latency_ms, 0.0,
                dropped_reason="packet_loss",
            )

        transfer_s = link.transfer_time_s(payload_bytes)
        wall = transfer_s + link.latency_ms / 1000.0
        link.bytes_transferred += payload_bytes
        return TransmissionResult(
            True, payload_bytes, link.latency_ms, wall
        )

    # ------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        rows = []
        for link in self.links.values():
            rows.append({
                "src": link.src,
                "dst": link.dst,
                "latency_ms": round(link.latency_ms, 2),
                "bandwidth_mbps": link.bandwidth_mbps,
                "transmissions": link.transmissions,
                "losses": link.losses,
                "bytes_mb": round(link.bytes_transferred / (1024 * 1024), 3),
            })
        return {
            "topology": self.topo,
            "n_links": len(self.links),
            "links": rows,
        }

    # ------------------------------------------------------------------
    @classmethod
    def build_star(
        cls, config: Mapping[str, Any], aggregator_id: int, client_ids: list[int]
    ) -> NetworkSimulator:
        sim = cls(config)
        for cid in client_ids:
            sim.add_link(aggregator_id, cid)
            sim.add_link(cid, aggregator_id)
        LOGGER.info(
            "NetworkSimulator: star topology with %d clients", len(client_ids)
        )
        return sim
