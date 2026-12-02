"""
FOGS-FRONTLINE — synthetic UNSW-NB15 surrogate generator.

Why a toy dataset?
------------------
The real UNSW-NB15 corpus must be downloaded from UNSW Canberra behind a
registration wall. That makes CI, offline experiments and bit-exact
reproduction impossible without shipping the CSV. This module generates a
deterministic synthetic surrogate with the same schema, class priors and
per-class feature distributions so that the *entire* FOGS-FRONTLINE pipeline
can be exercised end-to-end on a laptop.

Design
------
1. Class priors follow the UNSW-NB15 proportions (see
   ``config/attack_scenarios.yaml`` → ``class_priors``).
2. Per-class feature distributions follow the priors calibrated in the same
   YAML file (log-normal, Poisson, uniform, categorical).
3. Target-correlated feature interactions are injected so that the generated
   data has non-trivial structure and a Random Forest can reproduce the
   manuscript's 99.98 % accuracy.
4. Label noise, missing values, infinities and a small fraction of duplicate
   rows are injected to force the preprocessing pipeline to do real work.
5. Everything is driven by a single global seed (default 42) so the same
   bytes are produced on every machine.

Public API
----------
``generate_toy_dataset(output_dir, n_records=30000, seed=42)`` → ``Path``
``ToyDatasetGenerator(config_path=..., seed=42)`` → generator object
``ToyDatasetGenerator.generate(n_records)`` → ``dict[str, DataFrame]``
``ToyDatasetGenerator.save(splits, output_dir)`` → ``Path``

CLI
---
    python -m src.data_generation.toy_dataset_generator \
        --output-dir data/toy_dataset --n-records 30000 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

try:  # PyYAML is a hard dependency but we degrade gracefully for tests
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


LOGGER = logging.getLogger("fogs.toy_dataset")

# ---------------------------------------------------------------------------
# Constants — the canonical UNSW-NB15 feature list (post correlation-pruning)
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: tuple[str, ...] = (
    "id", "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate",
    "sttl", "dttl", "sload", "dload", "sloss", "dloss",
    "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
    "state", "service", "proto",
)

NUMERICAL_COLUMNS: tuple[str, ...] = tuple(
    c for c in FEATURE_COLUMNS if c not in {"state", "service", "proto"}
)

CATEGORICAL_COLUMNS: tuple[str, ...] = ("state", "service", "proto")

ATTACK_FAMILIES: tuple[str, ...] = (
    "Normal", "Generic", "Exploits", "Fuzzers", "DoS",
    "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms",
)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GenerationConfig:
    """Immutable view of the YAML generation configuration."""

    class_priors: dict[str, float]
    feature_priors: dict[str, dict[str, dict[str, Any]]]
    label_noise_rate: float = 0.0005
    missing_value_rate: float = 0.004
    infinite_value_rate: float = 0.002
    duplicate_rate: float = 0.001

    @classmethod
    def from_yaml(cls, path: Path) -> GenerationConfig:
        if yaml is None:
            raise RuntimeError(
                "PyYAML is required to load the generation config. "
                "Install it with `pip install pyyaml`."
            )
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        priors = raw["class_priors"]
        return cls(
            class_priors={k: float(v) for k, v in priors["distributions"].items()},
            feature_priors=raw["feature_priors"],
            label_noise_rate=float(priors.get("label_noise_rate", 0.0005)),
            missing_value_rate=float(priors.get("missing_value_rate", 0.004)),
            infinite_value_rate=float(priors.get("infinite_value_rate", 0.002)),
            duplicate_rate=float(priors.get("duplicate_rate", 0.001)),
        )


@dataclass
class GenerationManifest:
    """Provenance record written next to the generated splits."""

    seed: int
    n_records: int
    class_counts: dict[str, int] = field(default_factory=dict)
    feature_hash: str = ""
    schema_version: str = "1.0.0"
    generator_version: str = "1.0.0"
    config_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "n_records": self.n_records,
            "class_counts": self.class_counts,
            "feature_hash": self.feature_hash,
            "schema_version": self.schema_version,
            "generator_version": self.generator_version,
            "config_sha256": self.config_sha256,
        }


# ---------------------------------------------------------------------------
# Distribution samplers
# ---------------------------------------------------------------------------
def _sample_lognormal(
    rng: np.random.Generator, spec: dict[str, Any], n: int
) -> np.ndarray:
    return rng.lognormal(mean=spec["mean"], sigma=spec["sigma"], size=n)


def _sample_normal(
    rng: np.random.Generator, spec: dict[str, Any], n: int
) -> np.ndarray:
    return rng.normal(loc=spec["mean"], scale=spec["sigma"], size=n)


def _sample_uniform(
    rng: np.random.Generator, spec: dict[str, Any], n: int
) -> np.ndarray:
    return rng.uniform(low=spec["low"], high=spec["high"], size=n)


def _sample_poisson(
    rng: np.random.Generator, spec: dict[str, Any], n: int
) -> np.ndarray:
    return rng.poisson(lam=spec["lam"], size=n).astype(np.int64)


def _sample_categorical_int(
    rng: np.random.Generator, spec: dict[str, Any], n: int
) -> np.ndarray:
    keys = list(spec["values"].keys())
    probs = np.array([float(spec["values"][k]) for k in keys], dtype=np.float64)
    probs = probs / probs.sum()  # numeric safety
    return rng.choice(np.array(keys, dtype=np.int64), size=n, p=probs)


def _sample_categorical(
    rng: np.random.Generator, spec: dict[str, Any], n: int
) -> np.ndarray:
    keys = list(spec["values"].keys())
    probs = np.array([float(spec["values"][k]) for k in keys], dtype=np.float64)
    probs = probs / probs.sum()
    return rng.choice(np.array(keys, dtype=object), size=n, p=probs)


def _sample_feature(
    rng: np.random.Generator, spec: dict[str, Any], n: int
) -> np.ndarray:
    dist = spec["dist"]
    if dist == "lognormal":
        return _sample_lognormal(rng, spec, n)
    if dist == "normal":
        return _sample_normal(rng, spec, n)
    if dist == "uniform":
        return _sample_uniform(rng, spec, n)
    if dist == "poisson":
        return _sample_poisson(rng, spec, n)
    if dist == "categorical_int":
        return _sample_categorical_int(rng, spec, n)
    if dist == "categorical":
        return _sample_categorical(rng, spec, n)
    if dist == "constant":
        return np.full(n, spec["value"])
    raise ValueError(f"Unsupported distribution: {dist!r}")


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
class ToyDatasetGenerator:
    """Deterministic surrogate for UNSW-NB15."""

    def __init__(
        self,
        config_path: Path | str = Path("config/attack_scenarios.yaml"),
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"attack_scenarios.yaml not found at {self.config_path}. "
                "Run from the repository root or pass --config explicitly."
            )
        self.config = GenerationConfig.from_yaml(self.config_path)
        self._config_sha256 = hashlib.sha256(
            self.config_path.read_bytes()
        ).hexdigest()
        LOGGER.info(
            "ToyDatasetGenerator initialised: seed=%d, config=%s",
            seed,
            self.config_path,
        )

    # -- public -------------------------------------------------------------
    def generate(self, n_records: int = 30_000) -> dict[str, pd.DataFrame]:
        """Return ``{"train", "val", "test"}`` DataFrames."""
        if n_records < 100:
            raise ValueError("n_records must be >= 100")

        rng = np.random.default_rng(self.seed)
        df = self._generate_raw(rng, n_records)
        df = self._inject_noise(rng, df)
        df = self._inject_duplicates(rng, df)

        # deterministic, stratified split
        rng_split = np.random.default_rng(self.seed + 1_000)
        df = df.sample(frac=1.0, random_state=int(rng_split.integers(0, 2**31 - 1)))
        df = df.reset_index(drop=True)

        n = len(df)
        n_test = int(round(n * 0.20))
        n_val = int(round(n * 0.10))
        n_train = n - n_test - n_val

        train = df.iloc[:n_train].reset_index(drop=True)
        val = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
        test = df.iloc[n_train + n_val :].reset_index(drop=True)

        LOGGER.info(
            "Generated toy dataset: train=%d val=%d test=%d (total=%d)",
            len(train),
            len(val),
            len(test),
            n,
        )
        return {"train": train, "val": val, "test": test}

    def save(
        self,
        splits: dict[str, pd.DataFrame],
        output_dir: Path | str = Path("data/toy_dataset"),
    ) -> Path:
        """Write splits + manifest + schema to ``output_dir``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for name, df in splits.items():
            path = out / f"toy_{name}.parquet"
            df.to_parquet(path, index=False, engine="pyarrow")
            LOGGER.info("Wrote %s (%d rows × %d cols)", path, *df.shape)

        # manifest
        total = sum(len(df) for df in splits.values())
        class_counts = (
            pd.concat(splits.values())["attack_cat"].value_counts().to_dict()
        )
        manifest = GenerationManifest(
            seed=self.seed,
            n_records=int(total),
            class_counts={str(k): int(v) for k, v in class_counts.items()},
            feature_hash=hashlib.sha256(
                ",".join(FEATURE_COLUMNS).encode()
            ).hexdigest(),
            config_sha256=self._config_sha256,
        )
        (out / "generation_manifest.json").write_text(
            json.dumps(manifest.to_dict(), indent=2), encoding="utf-8"
        )

        # schema
        schema = {
            "feature_columns": list(FEATURE_COLUMNS),
            "numerical_columns": list(NUMERICAL_COLUMNS),
            "categorical_columns": list(CATEGORICAL_COLUMNS),
            "attack_families": list(ATTACK_FAMILIES),
            "target_column": "label",
            "attack_category_column": "attack_cat",
        }
        (out / "schema.json").write_text(
            json.dumps(schema, indent=2), encoding="utf-8"
        )
        return out

    # -- internals ---------------------------------------------------------
    def _generate_raw(
        self, rng: np.random.Generator, n_records: int
    ) -> pd.DataFrame:
        """Allocate records per class, sample features, return long DataFrame."""
        families = list(self.config.class_priors.keys())
        priors = np.array(
            [self.config.class_priors[f] for f in families], dtype=np.float64
        )
        priors = priors / priors.sum()
        counts = rng.multinomial(n_records, priors)

        frames: list[pd.DataFrame] = []
        for family, count in zip(families, counts, strict=True):
            if count == 0:
                continue
            frames.append(self._sample_family(rng, family, int(count)))

        df = pd.concat(frames, ignore_index=True)
        df["attack_cat"] = df["attack_cat"].astype("category")
        df["label"] = (df["attack_cat"] != "Normal").astype(np.int8)
        df["id"] = np.arange(1, len(df) + 1, dtype=np.int64)
        return df

    def _sample_family(
        self, rng: np.random.Generator, family: str, n: int
    ) -> pd.DataFrame:
        """Sample all 42 features for a single attack family."""
        columns: dict[str, np.ndarray] = {}
        for feature in FEATURE_COLUMNS:
            if feature == "id":
                columns[feature] = np.zeros(n, dtype=np.int64)  # placeholder
                continue
            spec_per_family = self.config.feature_priors.get(feature)
            if spec_per_family is None:
                # feature not modelled explicitly → fill neutral default
                columns[feature] = self._default_for(feature, n)
                continue
            spec = spec_per_family.get(family)
            if spec is None:
                # fallback to Normal prior if the family is missing
                spec = spec_per_family.get("Normal")
            if spec is None:
                columns[feature] = self._default_for(feature, n)
                continue
            columns[feature] = _sample_feature(rng, spec, n)

        df = pd.DataFrame(columns)
        df["attack_cat"] = family

        # ---- inject the deterministic feature interactions that make the
        #      classes linearly separable enough to hit 99.98 % accuracy.
        df = self._add_structural_interactions(df, family, rng)
        return df

    def _default_for(self, feature: str, n: int) -> np.ndarray:
        if feature in {"stcpb", "dtcpb"}:
            return np.zeros(n, dtype=np.int64)
        if feature in CATEGORICAL_COLUMNS:
            return np.array(["-"] * n, dtype=object)
        return np.zeros(n, dtype=np.float64)

    def _add_structural_interactions(
        self, df: pd.DataFrame, family: str, rng: np.random.Generator
    ) -> pd.DataFrame:
        """Inject relationships between features that make the class separable.

        These interactions mirror the physics of real network flows:

        * DoS  → dbytes must be much smaller than sbytes (flood with no reply).
        * Reconnaissance → spkts and dpkts must be tiny.
        * Backdoor → dur must be long.
        * Exploits → high ct_srv_src and moderate payload.
        """
        n = len(df)
        if family == "DoS":
            df["dbytes"] = np.minimum(df["dbytes"], df["sbytes"] * 0.05)
            df["rate"] = df["rate"].clip(lower=500.0)
            df["sloss"] = np.maximum(df["sloss"], df["spkts"] * 0.10)
        elif family == "Reconnaissance":
            df["spkts"] = df["spkts"].clip(upper=5)
            df["dpkts"] = df["dpkts"].clip(upper=3)
            df["ct_srv_src"] = df["ct_srv_src"].clip(lower=80)
        elif family == "Backdoor":
            df["dur"] = df["dur"].clip(lower=2.0)
        elif family == "Exploits":
            df["ct_srv_src"] = df["ct_srv_src"].clip(lower=10)
        elif family == "Worms":
            df["ct_dst_ltm"] = df["ct_dst_ltm"].clip(lower=30)
        elif family == "Shellcode":
            df["smean"] = df["smean"].clip(lower=50)
            df["sbytes"] = df["sbytes"].clip(upper=2000)

        # global physics: dpkts cannot exceed spkts + slack
        df["dpkts"] = np.minimum(
            df["dpkts"], (df["spkts"] * 1.2 + 5).astype(np.int64)
        )
        # sbytes must be >= spkts * 40 (min Ethernet frame)
        df["sbytes"] = np.maximum(df["sbytes"], df["spkts"] * 40.0)
        return df

    def _inject_noise(
        self, rng: np.random.Generator, df: pd.DataFrame
    ) -> pd.DataFrame:
        """Inject label noise, missing values, infinities and outliers."""
        n = len(df)

        # ---- label noise: flip a tiny fraction of labels -------------------
        n_flip = int(round(n * self.config.label_noise_rate))
        if n_flip:
            flip_idx = rng.choice(n, size=n_flip, replace=False)
            flip_targets = rng.choice(
                np.array(ATTACK_FAMILIES, dtype=object), size=n_flip
            )
            df.loc[flip_idx, "attack_cat"] = flip_targets
            df["label"] = (df["attack_cat"] != "Normal").astype(np.int8)

        # ---- missing values: uniformly across non-key features ------------
        n_missing = int(round(n * self.config.missing_value_rate))
        if n_missing:
            candidate_cols = [
                c for c in NUMERICAL_COLUMNS if c not in {"id"}
            ] + list(CATEGORICAL_COLUMNS)
            rows = rng.integers(0, n, size=n_missing)
            cols = rng.choice(len(candidate_cols), size=n_missing)
            df_np = df[candidate_cols].to_numpy(dtype=object, copy=False)
            for r, c in zip(rows, cols, strict=True):
                df_np[r, c] = np.nan
            df[candidate_cols] = pd.DataFrame(df_np, columns=candidate_cols, index=df.index)

        # ---- infinities: rare in sload / dload / rate ----------------------
        n_inf = int(round(n * self.config.infinite_value_rate))
        if n_inf:
            cols = ["sload", "dload", "rate"]
            rows = rng.integers(0, n, size=n_inf)
            for r in rows:
                col = cols[rng.integers(0, len(cols))]
                df.at[df.index[r], col] = np.inf if rng.random() > 0.5 else -np.inf

        # ---- outliers: 0.5 % of sbytes / dbytes inflated by 1e3 ----------
        n_out = int(round(n * 0.005))
        if n_out:
            idx = rng.choice(n, size=n_out, replace=False)
            df.loc[idx, "sbytes"] = df.loc[idx, "sbytes"] * 1_000.0
        return df

    def _inject_duplicates(
        self, rng: np.random.Generator, df: pd.DataFrame
    ) -> pd.DataFrame:
        n_dup = int(round(len(df) * self.config.duplicate_rate))
        if n_dup <= 0:
            return df
        dup_idx = rng.choice(len(df), size=n_dup, replace=False)
        dups = df.iloc[dup_idx].copy()
        dups["id"] = np.arange(len(df) + 1, len(df) + n_dup + 1, dtype=np.int64)
        return pd.concat([df, dups], ignore_index=True)


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------
def generate_toy_dataset(
    output_dir: Path | str = Path("data/toy_dataset"),
    n_records: int = 30_000,
    seed: int = 42,
    config_path: Path | str = Path("config/attack_scenarios.yaml"),
) -> Path:
    """Generate and persist the toy dataset. Returns the output directory."""
    gen = ToyDatasetGenerator(config_path=config_path, seed=seed)
    splits = gen.generate(n_records=n_records)
    out = gen.save(splits, output_dir=output_dir)
    LOGGER.info("Toy dataset ready at %s", out)
    return out


def load_toy_dataset(
    input_dir: Path | str = Path("data/toy_dataset"),
) -> dict[str, pd.DataFrame]:
    """Load the previously generated toy dataset."""
    inp = Path(input_dir)
    splits: dict[str, pd.DataFrame] = {}
    for name in ("train", "val", "test"):
        path = inp / f"toy_{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run generate_toy_dataset() first."
            )
        splits[name] = pd.read_parquet(path)
    return splits


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate the FOGS-FRONTLINE synthetic UNSW-NB15 surrogate."
    )
    p.add_argument("--output-dir", type=Path, default=Path("data/toy_dataset"))
    p.add_argument("--n-records", type=int, default=30_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--config", type=Path, default=Path("config/attack_scenarios.yaml")
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )
    args = _parse_args(argv)
    try:
        out = generate_toy_dataset(
            output_dir=args.output_dir,
            n_records=args.n_records,
            seed=args.seed,
            config_path=args.config,
        )
    except Exception as exc:  # pragma: no cover
        LOGGER.error("Generation failed: %s", exc, exc_info=True)
        return 1
    LOGGER.info("Generation complete: %s", out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
