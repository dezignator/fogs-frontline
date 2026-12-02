"""
FOGS-FRONTLINE — edge device emulator.

Reproduces the resource envelope of the 20 edge nodes used in the manuscript:

* 4 vCPU, 16 GB RAM, 1 × T4 (if configured)
* emulated WAN latency ∈ [20 ms, 150 ms]
* 2 % per-round failure injection
* per-node deterministic seed offset

An ``EdgeDevice`` is a thin wrapper around an ``IDSClient`` plus a resource
ledger and a simple failure model. It is *not* a system-call sandbox — it is
a research-grade instrument for measuring how FML behaves under heterogeneous
hardware and unreliable connectivity.

Public API
----------
``EdgeDevice(config, client_id)``
``assign_partition(X_train, y_train, X_test, y_test)``
``execute_round(global_params, round_idx)``  → (params, n_examples, metrics)
``snapshot()``                                 → dict
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from src.federated.client import IDSClient

LOGGER = logging.getLogger("fogs.simulation.edge")


# ---------------------------------------------------------------------------
@dataclass
class ResourceLedger:
    cpu_seconds_used: float = 0.0
    peak_ram_mb: float = 0.0
    bytes_sent: int = 0
    bytes_received: int = 0
    rounds_participated: int = 0
    rounds_failed: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "cpu_seconds_used": round(self.cpu_seconds_used, 3),
            "peak_ram_mb": round(self.peak_ram_mb, 1),
            "bytes_sent_mb": round(self.bytes_sent / (1024 * 1024), 3),
            "bytes_received_mb": round(self.bytes_received / (1024 * 1024), 3),
            "rounds_participated": self.rounds_participated,
            "rounds_failed": self.rounds_failed,
        }


@dataclass
class EdgeDevice:
    client_id: int
    config: Mapping[str, Any]
    rng: random.Random = field(init=False)
    ledger: ResourceLedger = field(default_factory=ResourceLedger)
    client: IDSClient | None = None
    failed_last_round: bool = False

    def __post_init__(self) -> None:
        seed = int(self.config.get("experiment", {}).get("seed", 42))
        self.rng = random.Random(seed + self.client_id)

        hw = self.config.get("hardware", {}).get("edge_nodes", {})
        self.cpu_cores = int(hw.get("cpu", "4 vCPU").split()[0]) if isinstance(hw.get("cpu"), str) else 4
        self.ram_gb = int(hw.get("ram_gb", 16))
        net = self.config.get("simulation", {}).get("edge_device", {})
        self.latency_range = net.get("network_latency_ms", [20, 150])
        self.failure_rate = float(net.get("failure_rate", 0.02))
        self.bandwidth_mbps = float(net.get("bandwidth_mbps", 1000))

        LOGGER.debug(
            "EdgeDevice %d: %d cores, %d GB RAM, latency ∈ %s ms, fail_rate=%.3f",
            self.client_id, self.cpu_cores, self.ram_gb,
            self.latency_range, self.failure_rate,
        )

    # ------------------------------------------------------------------
    def assign_partition(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        self.client = IDSClient(
            client_id=self.client_id,
            config=self.config,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )

    # ------------------------------------------------------------------
    def execute_round(
        self,
        global_params: list[np.ndarray],
        round_idx: int,
    ) -> tuple[list[np.ndarray], int, dict[str, Any]]:
        if self.client is None:
            raise RuntimeError("EdgeDevice.assign_partition must be called first.")

        # 1. failure injection
        if self.rng.random() < self.failure_rate:
            self.ledger.rounds_failed += 1
            self.failed_last_round = True
            LOGGER.warning("EdgeDevice %d failed round %d (injected)", self.client_id, round_idx)
            return global_params, 0, {"client_id": self.client_id, "failed": True}

        self.failed_last_round = False

        # 2. emulate WAN latency
        latency_ms = self.rng.uniform(*self.latency_range)
        time.sleep(min(latency_ms / 10_000.0, 0.02))  # scaled sleep

        # 3. run local fit
        t0 = time.perf_counter()
        params, n_examples, metrics = self.client.fit(global_params, config={"round": round_idx})
        elapsed = time.perf_counter() - t0

        # 4. update ledger
        self.ledger.cpu_seconds_used += elapsed
        params_bytes = sum(p.nbytes for p in params)
        self.ledger.bytes_sent += params_bytes
        self.ledger.bytes_received += sum(p.nbytes for p in global_params)
        self.ledger.rounds_participated += 1
        # estimate RAM usage (rough upper bound from parameter size)
        self.ledger.peak_ram_mb = max(self.ledger.peak_ram_mb, params_bytes / (1024 * 1024) * 8)

        metrics = dict(metrics)
        metrics["wan_latency_ms"] = float(latency_ms)
        metrics["elapsed_s"] = float(elapsed)
        metrics["client_id"] = self.client_id
        return params, n_examples, metrics

    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "cpu_cores": self.cpu_cores,
            "ram_gb": self.ram_gb,
            "latency_range_ms": list(self.latency_range),
            "failure_rate": self.failure_rate,
            **self.ledger.snapshot(),
        }


# ---------------------------------------------------------------------------
class EdgeDevicePool:
    """Convenience collection of ``EdgeDevice`` objects."""

    def __init__(self, config: Mapping[str, Any], n_devices: int) -> None:
        self.config = config
        self.devices = [EdgeDevice(client_id=i, config=config) for i in range(n_devices)]
        LOGGER.info("EdgeDevicePool: %d devices", n_devices)

    def __len__(self) -> int:
        return len(self.devices)

    def __getitem__(self, idx: int) -> EdgeDevice:
        return self.devices[idx]

    def assign(self, partitions: list[dict[str, np.ndarray]]) -> None:
        if len(partitions) < len(self.devices):
            raise ValueError(
                f"Need {len(self.devices)} partitions, got {len(partitions)}"
            )
        for dev, part in zip(self.devices, partitions, strict=False):
            dev.assign_partition(
                part["X_train"], part["y_train"], part["X_test"], part["y_test"]
            )

    def pool_snapshot(self) -> dict[str, Any]:
        snaps = [d.snapshot() for d in self.devices]
        return {
            "n_devices": len(snaps),
            "total_cpu_seconds": sum(s["cpu_seconds_used"] for s in snaps),
            "total_bytes_mb": sum(s["bytes_sent_mb"] + s["bytes_received_mb"] for s in snaps),
            "total_rounds_failed": sum(s["rounds_failed"] for s in snaps),
            "per_device": snaps,
        }
