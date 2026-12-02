# Architecture

Companion to *"On the fog's frontline: a federated machine learning approach for
industrial network threat detection and intrusion prevention"* (Ali, 2025).

## Module dependency graph

┌────────────────────────────────────────────────────────────────────┐
│ scripts/ (entry points) │
│ run_full_pipeline.py run_federated_training.py │
│ run_evaluation.py run_attack_simulation.py │
└────────────┬───────────────────────────────────────────────────────┘
│
┌─────────▼──────────────────────────────────────────────────┐
│ src/ │
│ │
│ ┌──────────────────┐ ┌──────────────────┐ │
│ │ preprocessing/ │◄──┤ data_generation/ │ │
│ │ preprocessor │ │ toy_dataset │ │
│ │ feature_engineer │ │ unsw_simulator │ │
│ │ feature_selector │ │ attack_simulator │ │
│ └────────┬─────────┘ └──────────────────┘ │
│ │ │
│ ┌────────▼─────────┐ │
│ │ models/ │ │
│ │ random_forest │ │
│ │ neural_network │ │
│ │ model_factory │ │
│ └────────┬─────────┘ │
│ │ │
│ ┌────────▼──────────────────────────┐ │
│ │ federated/ │ │
│ │ client server aggregation │ │
│ │ differential_privacy │ │
│ │ secure_aggregation │ │
│ └────────┬──────────────────────────┘ │
│ │ │
│ ┌────────┴─────────┐ ┌──────────────────┐ │
│ │ evaluation/ │ │ explainability/ │ │
│ │ metrics │ │ shap_analyzer │ │
│ │ cross_validation │ └──────────────────┘ │
│ │ evaluator │ │
│ └────────┬─────────┘ │
│ │ │
│ ┌────────▼─────────┐ ┌──────────────────┐ │
│ │ simulation/ │ │ visualization/ │ │
│ │ edge_device │ │ plots │ │
│ │ network_sim │ │ dashboard │ │
│ │ traffic_gen │ └──────────────────┘ │
│ └──────────────────┘ │
└────────────────────────────────────────────────────────────┘

## Data flow (Figure 1)
UNSW-NB15 dataset
│
▼
Preprocessing ────────► Feature engineering ────────► Feature scaling
│ │
▼ ▼
Model training (Local FML on edge devices) ◄──── Feature selection
│
▼
Model evaluation (aggregated global model)
│
▼
Anomaly detection
│
▼
Security actions

## Federated training flow

┌─────────────┐ ┌──────────────┐ ┌─────────────┐
│ Edge 1 │ │ Aggregator │ │ Edge N │
│ (private D₁)│ │ │ │ (private Dₙ)│
└──────┬──────┘ └──────┬───────┘ └──────┬──────┘
│ │ │
│ get_parameters() │ │
│──────────────────────────►│◄───────────────────────────│
│ │ │
│ fit(D₁, θ) │ │
│ ─── locally ─── │ fit(Dₙ, θ) │
│ │ ─── locally ─── │
│ │ │
│ privatise(θ₁) │ │
│ (clip + noise) │ privatise(θₙ) │
│ │ │
│ θ₁ ⊕ SecAgg │ θₙ ⊕ SecAgg │
│──────────────────────────►│◄───────────────────────────│
│ │ │
│ FedAvg(θ₁, ..., θₙ) │
│ apply DP accounting │
│ │ │
│ θ_global (t+1) │ │
│◄──────────────────────────┼───────────────────────────►│
│ │ │
│ repeat until convergence │

## Key design decisions

| Decision | Rationale |
|----------|-----------|
| **No raw data ever leaves a client** | Compliance with IEC 62443 / NIS2; matches the paper's privacy claim |
| **Gaussian DP + threshold Paillier** | DP alone protects against inference; SecAgg protects against honest-but-curious aggregators |
| **FedAvg for MLP, tree-merge for RF** | FedAvg is meaningful for continuous parameters; tree-merge is the correct analogue for tree ensembles |
| **Dirichlet partition (α = 0.5)** | Deliberately non-IID to reflect industrial heterogeneity |
| **Two-stage feature pipeline** | FE adds domain signal; selector prunes redundancy (r > 0.95) |
| **Deterministic seed everywhere** | `seed = 42` across NumPy, sklearn, torch, Flower, per-client offsets |

## Privacy guarantees

* **Differential privacy**: every client update is clipped to L2 norm ≤ C and
  has N(0, (σC)²) noise added before aggregation. RDP accounting is composed
  across rounds; (ε, δ) reported for the configured budget (ε = 1.0, δ = 1e-5).
* **Secure aggregation**: individual updates are encrypted under a threshold
  Paillier key with t = 15 of n = 20. Decryption of the aggregate is the only
  operation the aggregator can perform; individual updates remain hidden even
  from a fully compromised aggregator, as long as ≥ 5 clients are honest.
* **Replay protection**: every client message carries an HMAC-SHA256 tag under
  a shared per-client key.
