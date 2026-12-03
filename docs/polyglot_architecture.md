# Polyglot Architecture

Why does FOGS-FRONTLINE use multiple languages?

Because a real-world Industrial IoT intrusion detection system cannot run entirely in Python. Edge devices (PLCs, RTUs) often lack a Python runtime, the central aggregator must handle massive concurrency, and cryptographic operations require memory safety.

## Language Distribution

| Language | Role | Directory |
|----------|------|-----------|
| **Python** | Orchestration, ML modeling (Scikit-learn/PyTorch), data preprocessing, simulation, SHAP explainability. | `src/`, `scripts/` |
| **Go** | High-concurrency central aggregator. Handles simultaneous weight updates from 20+ edge nodes using goroutines. | `go/cmd/aggregator/` |
| **Rust** | Memory-safe edge DP client. Responsible for Gaussian noise injection and L2 clipping without garbage collection overhead. | `rust/src/` |
| **C++** | Ultra-low latency inference. Compiles the Random Forest into native binaries for execution directly on constrained edge devices. | `cpp/edge_inference/` |
| **SQL** | Telemetry and auditing. Tracks the RDP budget over rounds and logs attack detections. | `database/` |
| **Docker / Bash** | Cluster orchestration. Spins up the 20-node topology for simulation. | `docker/`, `scripts/` |

## Integration Flow

1. **Python** preprocesses the UNSW-NB15 dataset and trains the initial global model.
2. **Docker Compose** spins up the cluster (1 Go aggregator + 20 Rust/C++ edge nodes).
3. **Rust Edge Nodes** perform local training (or receive weights from Python), apply DP noise, and send updates via HTTP/gRPC to the Go Aggregator.
4. **Go Aggregator** performs FedAvg, verifies SecAgg, and writes metrics to the **SQL** database.
5. **C++ Inference Engine** runs on the edge to detect real-time threats.
6. **Python** pulls the final global model and generates SHAP explainability reports.
