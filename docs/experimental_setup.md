# Experimental Setup

Reproduction details for every experiment in the manuscript.

## Hardware

### Reference aggregator

| Component | Specification |
|-----------|---------------|
| CPU | 2 × Intel Xeon Gold 6338 (128 threads) |
| RAM | 256 GB DDR4-3200 |
| GPU | 2 × NVIDIA A100 80 GB (NVLink) |
| Storage | 4 TB NVMe + 2 TB SATA SSD |
| Network | 10 GbE + 1 GbE |
| OS | Ubuntu 22.04 LTS |
| CUDA / cuDNN | 12.2 / 8.9.5 |
| Python | 3.10.14 |

### Reference edge node (× 20)

| Component | Specification |
|-----------|---------------|
| CPU | 4 vCPU (Intel Xeon slice) |
| RAM | 16 GB |
| GPU | 1 × NVIDIA T4 (16 GB) |
| Storage | 100 GB SSD |
| Network | 1 GbE, WAN latency 20–150 ms |
| OS | Ubuntu 22.04 LTS |

### Minimum hardware to reproduce

The toy-dataset pipeline runs end-to-end on a **4 vCPU / 8 GB RAM laptop**
in ~ 4 minutes. See `config/hardware_config.yaml` → `developer_laptop`.

## Hyperparameters

Full list in `config/config.yaml`. The most sensitive:

| Parameter | Value | Location |
|-----------|-------|----------|
| Global seed | 42 | `experiment.seed` |
| FL clients | 20 | `federated.num_clients` |
| FL rounds | 50 (early stop patience 5) | `federated.num_rounds` |
| Client epochs | 5 | `federated.client_epochs` |
| Batch size | 64 | `federated.batch_size` |
| Aggregator | FedAvg | `federated.aggregation` |
| Dirichlet α | 0.5 | `federated.dirichlet_alpha` |
| DP ε | 1.0 | `privacy.differential_privacy.epsilon` |
| DP δ | 1e-5 | `privacy.differential_privacy.delta` |
| DP noise σ | 1.1 | `privacy.differential_privacy.noise_multiplier` |
| DP clip C | 1.0 | `privacy.differential_privacy.max_grad_norm` |
| SecAgg key size | 2048 | `privacy.secure_aggregation.key_size` |
| SecAgg threshold | 15 / 20 | `privacy.secure_aggregation.threshold` |
| RF estimators | 200 | `model.random_forest.n_estimators` |
| RF max depth | 30 | `model.random_forest.max_depth` |
| Feature selection | correlation @ 0.95 | `data.preprocessing.correlation_threshold` |
| CV folds | 5 | `evaluation.k_folds` |
| Bootstrap resamples | 1000 | `evaluation.bootstrap_ci.n_resamples` |

## Reproduction commands

### 1. Install

```bash
git clone https://github.com/dezignator/fogs-frontline.git
cd fogs-frontline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
