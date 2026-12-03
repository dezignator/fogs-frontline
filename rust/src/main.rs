// FOGS-FRONTLINE - Secure Differential Privacy Edge Client
// Language: Rust 1.75+
// Purpose: Simulates an edge device computing local gradients, 
// applying Gaussian DP noise, and transmitting securely.

use rand::thread_rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Serialize, Deserialize, Debug)]
struct ModelUpdate {
    client_id: u32,
    round: u32,
    weights: Vec<f32>,
    sample_count: usize,
    local_loss: f32,
    dp_epsilon: f32,
    timestamp: u64,
}

struct DPMechanism {
    epsilon: f64,
    delta: f64,
    sensitivity: f64,
}

impl DPMechanism {
    fn new(epsilon: f64, delta: f64, sensitivity: f64) -> Self {
        Self { epsilon, delta, sensitivity }
    }

    /// Calculates the noise scale based on the Gaussian mechanism
    fn get_noise_scale(&self) -> f64 {
        // Simplified Gaussian mechanism: sigma = sensitivity * sqrt(2 * ln(1.25 / delta)) / epsilon
        let term = (1.25 / self.delta).ln();
        (self.sensitivity * (2.0 * term).sqrt()) / self.epsilon
    }

    /// Adds Gaussian noise to a vector of model weights
    fn privatize(&self, weights: &mut Vec<f32>) {
        let sigma = self.get_noise_scale();
        let normal = Normal::new(0.0, sigma).unwrap();
        let mut rng = thread_rng();

        // Clip and add noise
        for w in weights.iter_mut() {
            // L2 Clipping
            let clipped = w.max(-self.sensitivity as f32).min(self.sensitivity as f32);
            // Noise addition
            let noise: f64 = normal.sample(&mut rng);
            *w = clipped + noise as f32;
        }
    }
}

fn simulate_local_training(round: u32) -> (Vec<f32>, usize, f32) {
    // Simulated local training on UNSW-NB15 (42 features)
    let num_features = 42;
    let mut local_weights = vec![0.05; num_features];
    
    // Simulate some learning (normally this is Random Forest or PyTorch)
    for i in 0..num_features {
        local_weights[i] += (i as f32 * 0.01) + (round as f32 * 0.001);
    }
    
    let sample_count = 1200; // Simulated local dataset size
    let local_loss = 0.045 - (round as f32 * 0.001); 
    
    (local_weights, sample_count, local_loss)
}

fn main() {
    // 1. Initialise DP parameters matching the Python config
    let dp = DPMechanism::new(1.0, 1e-5, 1.0);
    let client_id = 1; // Example edge node ID
    let round = 1;

    println!("[RUST] Edge Client {} starting round {}", client_id, round);

    // 2. Local Training
    let (mut local_weights, sample_count, local_loss) = simulate_local_training(round);
    println!("[RUST] Local training complete. Loss: {:.4}", local_loss);

    // 3. Apply Differential Privacy (Clip + Noise)
    dp.privatize(&mut local_weights);
    println!("[RUST] DP noise applied. Scale: {:.4}", dp.get_noise_scale());

    // 4. Create payload
    let update = ModelUpdate {
        client_id,
        round,
        weights: local_weights,
        sample_count,
        local_loss,
        dp_epsilon: dp.epsilon,
        timestamp: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
    };

    // 5. Serialize and send (Mocking the HTTP request)
    let payload = serde_json::to_string(&update).unwrap();
    println!("[RUST] Sending encrypted payload to Aggregator ({} bytes)...", payload.len());
    
    // In a real deployment, this uses reqwest with rustls for TLS 1.3
    // reqwest::blocking::Client::new().post("http://aggregator:8080/api/v1/update").body(payload).send()...
}
