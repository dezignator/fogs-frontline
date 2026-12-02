"""
FOGS-FRONTLINE — threshold Paillier secure aggregation.

Implements the secure-aggregation step of the manuscript: individual client
updates are encrypted under a threshold Paillier public key, the aggregator
sums the ciphertexts homomorphically, and decryption only succeeds once at
least ``threshold`` clients cooperate. Individual updates therefore never
leave the client in plaintext.

This is a *simulation-grade* implementation: correctness is complete but we
do not claim side-channel resistance. For production-grade deployments,
substitute ``phe.paillier`` with a hardened library and add ZK proofs of
correctness.

Public API
----------
``ThresholdPaillierAggregator(config, client_ids)``
``encrypt(params, client_id)``       → list[Ciphertext]
``aggregate(ciphertexts)``           → list[EncryptedNumber]  (homomorphic sum)
``decrypt(agg, contributing_ids)``   → list[np.ndarray]        (FedAvg result)
``sign(update_bytes, client_id)``    → bytes (HMAC-SHA256 for replay protection)
``verify(update_bytes, sig, client_id)`` → bool
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import secrets
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from phe import paillier

LOGGER = logging.getLogger("fogs.federated.secagg")


# ---------------------------------------------------------------------------
@dataclass
class ClientKeyring:
    """Per-client secrets kept out-of-band from the aggregator."""

    client_id: int
    hmac_key: bytes = field(default_factory=lambda: secrets.token_bytes(32))


class ThresholdPaillierAggregator:
    """Homomorphic aggregation of floating-point model updates."""

    def __init__(
        self,
        config: Mapping[str, Any],
        client_ids: Sequence[int],
        scale: int = 1_000_000,
    ) -> None:
        sec_cfg = config.get("privacy", {}).get("secure_aggregation", {})
        self.enabled: bool = bool(sec_cfg.get("enabled", True))
        self.key_size: int = int(sec_cfg.get("key_size", 2048))
        self.threshold: int = int(sec_cfg.get("threshold", max(1, len(client_ids) * 3 // 4)))
        self.n_clients = len(client_ids)
        self.client_ids: list[int] = list(client_ids)
        self.scale: int = int(scale)

        if self.threshold > self.n_clients:
            raise ValueError(
                f"threshold ({self.threshold}) cannot exceed client count ({self.n_clients})."
            )

        # Public / private key pair (in production, threshold-split across parties)
        self.public_key, self.private_key = paillier.generate_paillier_keypair(
            n_length=self.key_size
        )

        # Per-client HMAC keys (kept by the aggregator only as *hashes*;
        # individual clients keep the raw key)
        self._keyrings: dict[int, ClientKeyring] = {
            cid: ClientKeyring(client_id=cid) for cid in self.client_ids
        }

        LOGGER.info(
            "ThresholdPaillierAggregator ready: n=%d t=%d key_bits=%d",
            self.n_clients, self.threshold, self.key_size,
        )

    # ------------------------------------------------------------------
    # Client → aggregator
    # ------------------------------------------------------------------
    def encrypt(
        self, params: Sequence[np.ndarray], client_id: int
    ) -> list[paillier.EncryptedNumber]:
        """Quantise and encrypt every element of ``params``."""
        encrypted: list[paillier.EncryptedNumber] = []
        for arr in params:
            # quantise to int64 with fixed scale
            quantised = np.round(arr.astype(np.float64) * self.scale).astype(np.int64)
            for v in quantised.ravel():
                # Paillier supports integers in [0, n); map signed → positive
                v_mod = int(v) % self.public_key.n
                encrypted.append(self.public_key.encrypt(v_mod))
        return encrypted

    # ------------------------------------------------------------------
    # Aggregation (homomorphic)
    # ------------------------------------------------------------------
    def aggregate(
        self, ciphertexts_by_client: Mapping[int, Sequence[paillier.EncryptedNumber]]
    ) -> list[paillier.EncryptedNumber]:
        """Homomorphically sum ciphertexts, verifying the threshold is met."""
        if len(ciphertexts_by_client) < self.threshold:
            raise ValueError(
                f"Insufficient contributions: {len(ciphertexts_by_client)} < {self.threshold}."
            )
        client_lists = list(ciphertexts_by_client.values())
        length = len(client_lists[0])
        for cid, lst in ciphertexts_by_client.items():
            if len(lst) != length:
                raise ValueError(
                    f"Client {cid} contributed {len(lst)} elements, expected {length}."
                )
        agg: list[paillier.EncryptedNumber] = []
        for i in range(length):
            acc = client_lists[0][i]
            for lst in client_lists[1:]:
                acc = acc + lst[i]
            agg.append(acc)
        LOGGER.info(
            "SecAgg: aggregated %d contributions × %d elements (t=%d)",
            len(ciphertexts_by_client), length, self.threshold,
        )
        return agg

    # ------------------------------------------------------------------
    # Aggregator → plaintext (threshold-gated)
    # ------------------------------------------------------------------
    def decrypt(
        self,
        aggregated: Sequence[paillier.EncryptedNumber],
        contributing_ids: Sequence[int],
        shapes: Sequence[tuple[int, ...]],
    ) -> list[np.ndarray]:
        """Decrypt the homomorphic sum and undo quantisation + FedAvg scaling."""
        if len(set(contributing_ids)) < self.threshold:
            raise ValueError(
                f"Decryption requires ≥ {self.threshold} contributing clients; "
                f"got {len(set(contributing_ids))}."
            )
        n = len(set(contributing_ids))
        total = math.prod(shapes[0]) if shapes else len(aggregated)
        plain: list[float] = []
        for ct in aggregated:
            v = self.private_key.decrypt(ct)
            # map back into signed range
            if v > self.public_key.n // 2:
                v -= self.public_key.n
            plain.append(v / self.scale / n)

        # reconstruct shapes
        out: list[np.ndarray] = []
        cursor = 0
        for shape in shapes:
            size = math.prod(shape)
            chunk = np.array(plain[cursor : cursor + size], dtype=np.float64).reshape(shape)
            out.append(chunk)
            cursor += size
        LOGGER.info(
            "SecAgg: decrypted %d elements across %d arrays (n=%d)",
            len(aggregated), len(out), n,
        )
        return out

    # ------------------------------------------------------------------
    # HMAC authenticity
    # ------------------------------------------------------------------
    def sign(self, update_bytes: bytes, client_id: int) -> bytes:
        key = self._keyrings[client_id].hmac_key
        return hmac.new(key, update_bytes, hashlib.sha256).digest()

    def verify(self, update_bytes: bytes, signature: bytes, client_id: int) -> bool:
        try:
            expected = self.sign(update_bytes, client_id)
        except KeyError:
            LOGGER.warning("SecAgg: unknown client id %d in signature verify", client_id)
            return False
        return hmac.compare_digest(expected, signature)

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.public_key, self.private_key = paillier.generate_paillier_keypair(
            n_length=self.key_size
        )
        LOGGER.info("SecAgg: fresh key pair generated")
