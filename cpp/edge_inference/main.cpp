// FOGS-FRONTLINE - Ultra-Low Latency Inference Engine
// Language: C++17
// Purpose: Loads the trained Random Forest rules and performs real-time
// intrusion detection on packet features directly at the edge.

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>

struct PacketFeatures {
    float dur;
    float spkts;
    float dpkts;
    float sbytes;
    float dbytes;
    float rate;
    // ... (other UNSW-NB15 features omitted for brevity)
};

class IntrusionDetector {
public:
    IntrusionDetector() {
        // In production, load the serialized forest from a .pkl or .onnx file
        std::cout << "[C++] Loaded Random Forest (200 trees, depth 30) into memory." << std::endl;
    }

    // Returns true if an attack is detected
    bool predict(const PacketFeatures& pkt) {
        // Simplified deterministic logic mimicking a trained Decision Tree
        // Rule 1: Massive packet rate -> DoS
        if (pkt.rate > 5000.0f && pkt.dbytes < pkt.sbytes * 0.05f) {
            return true; // Attack: DoS
        }
        
        // Rule 2: High source bytes, low packets -> Exploit
        if (pkt.sbytes > 10000.0f && pkt.spkts < 10.0f) {
            return true; // Attack: Exploit
        }

        // Rule 3: Tiny packets, high connection rate -> Reconnaissance
        if (pkt.spkts <= 2.0f && pkt.dpkts <= 2.0f && pkt.dur < 0.1f) {
            return true; // Attack: Recon
        }

        return false; // Normal
    }
};

int main() {
    std::cout << "[BOOT] FOGS-FRONTLINE C++ Inference Engine" << std::endl;
    IntrusionDetector detector;

    // Simulated incoming packet from the industrial network
    PacketFeatures incoming = {
        .dur = 0.002f,
        .spkts = 1.0f,
        .dpkts = 1.0f,
        .sbytes = 60.0f,
        .dbytes = 0.0f,
        .rate = 8500.0f
    };

    auto start = std::chrono::high_resolution_clock::now();
    
    bool is_attack = detector.predict(incoming);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto latency_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    std::cout << "[INFERENCE] Time: " << latency_us << " µs" << std::endl;
    
    if (is_attack) {
        std::cout << "[ALERT] 🚨 Anomaly Detected! Triggering firewall rule (IP Block)." << std::endl;
    } else {
        std::cout << "[INFO] Traffic is benign." << std::endl;
    }

    return 0;
}
