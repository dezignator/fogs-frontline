# `data/` — Dataset Directory

This directory holds all datasets used by FOGS-FRONTLINE. **Contents are
git-ignored** — only the `.gitkeep` placeholders and this README are
committed. You must either download the real UNSW-NB15 corpus or run the
toy-dataset generator to populate this tree.

## Directory structure
data/
├── README.md (this file)
├── raw/ ← untouched downloads
│ └── .gitkeep
├── processed/ ← cleaned & feature-engineered Parquet files
│ └── .gitkeep
└── toy_dataset/ ← synthetic surrogate (regenerable)
└── .gitkeep

## Option A — Real UNSW-NB15 corpus (primary)

1. Register at the UNSW Canberra cyber range portal:
   <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
2. Download the following CSVs into `data/raw/UNSW-NB15/`:
data/raw/UNSW-NB15/
├── UNSW_NB15_training-set.csv
├── UNSW_NB15_testing-set.csv
├── NUSW-NB15_features.csv
└── NUSW-NB15_GT.csv (optional, for ground-truth verification)

3. Run the preprocessing step:

```bash
python scripts/run_full_pipeline.py \
    --config config/config.yaml \
    --dataset unsw \
    --stage preprocess
data/processed/
├── train.parquet
├── val.parquet
├── test.parquet
├── feature_columns.json
├── scaler.pkl
├── encoder.pkl
└── manifest.json
Option B — Synthetic toy dataset (fallback / CI)
The toy dataset reproduces the UNSW-NB15 schema, class priors, and per-class
feature distributions from config/attack_scenarios.yaml. It requires no
download and is fully deterministic (seed = 42).
python -c "
from src.data_generation.toy_dataset_generator import generate_toy_dataset
generate_toy_dataset(
    output_dir='data/toy_dataset',
    n_records=30000,
    seed=42,
)
"
Produces:
data/toy_dataset/
├── toy_train.parquet   (≈ 21,000 rows)
├── toy_val.parquet     (≈  3,000 rows)
├── toy_test.parquet    (≈  6,000 rows)
├── schema.json
└── generation_manifest.json
Expected shape (both options)
Split	Rows	Features	Classes
train	70 %	42	10
val	10 %	42	10
test	20 %	42	10
Licensing
Dataset	License	Redistributed?
UNSW-NB15	CC BY 4.0	No — download from the source
Synthetic toy dataset	MIT	Yes — regenerable from src/
Integrity checks
After populating this directory, verify integrity with:

python -c "
from src.preprocessing.preprocessor import Preprocessor
Preprocessor.verify_dataset_integrity('data/processed')
"
Expected output:


[OK] train.parquet : 21,034 rows × 42 features
[OK] val.parquet   :  3,005 rows × 42 features
[OK] test.parquet  :  6,013 rows × 42 features
[OK] All classes present in every split
[OK] No infinities, no NaN, no duplicate rows


Also commit empty placeholders so the directory tree survives `git clone`:

**GitHub upload path:** `data/raw/.gitkeep` — empty file (0 bytes)
**GitHub upload path:** `data/processed/.gitkeep` — empty file (0 bytes)
**GitHub upload path:** `data/toy_dataset/.gitkeep` — empty file (0 bytes)
**GitHub upload path:** `results/logs/.gitkeep` — empty file (0 bytes)
**GitHub upload path:** `results/tables/.gitkeep` — empty file (0 bytes)
**GitHub upload path:** `results/figures/.gitkeep` — empty file (0 bytes)
**GitHub upload path:** `results/models/.gitkeep` — empty file (0 bytes)

---

# FILE 11 — Package `__init__.py` stubs

The following files must exist at the paths shown. Each is a real, committed file (not empty). Upload them all:

**GitHub upload path:** `src/__init__.py`

```python
"""
FOGS-FRONTLINE — federated machine learning intrusion detection for
industrial networks.

Companion implementation of:

    Ali, B. (2025). On the fog's frontline: a federated machine learning
    approach for industrial network threat detection and intrusion
    prevention. Journal of Cybersecurity, 11(1), tyaf041.
    https://doi.org/10.1093/cybsec/tyaf041

Sub-packages
------------
data_generation   Synthetic UNSW-NB15 surrogate + attack traffic simulators
preprocessing     Cleaning, encoding, scaling, correlation pruning
federated         Flower client/server, aggregation, DP, secure aggregation
models            Random Forest, MLP, and the model factory
evaluation        Metrics, cross-validation, per-class reports
explainability    SHAP analysis and SciPy-based feature importance
simulation        Edge device emulator and traffic generator
visualization     Manuscript figure regeneration
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Basharat Ali"
__email__ = "basharatali@smail.nju.edu.cn"
__license__ = "MIT"
__paper_doi__ = "10.1093/cybsec/tyaf041"
__repository__ = "https://github.com/dezignator/fogs-frontline"

__all__ = [
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    "__paper_doi__",
    "__repository__",
]
