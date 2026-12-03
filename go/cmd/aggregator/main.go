// FOGS-FRONTLINE - High-Concurrency Federated Aggregator
// Language: Go 1.21+
// Purpose: Handles simultaneous model updates from edge nodes, computes FedAvg,
// and orchestrates the DP accounting.

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"net/http"
	"sync"
	"time"
)

// ModelUpdate represents the payload sent by an edge device.
type ModelUpdate struct {
	ClientID     int       `json:"client_id"`
	Round        int       `json:"round"`
	Weights      []float64 `json:"weights"`
	SampleCount  int       `json:"sample_count"`
	LocalLoss    float64   `json:"local_loss"`
	DP_Epsilon   float64   `json:"dp_epsilon"`
	Timestamp    int64     `json:"timestamp"`
}

// AggregatorState holds the global model and synchronization primitives.
type AggregatorState struct {
	mu            sync.RWMutex
	GlobalWeights []float64
	CurrentRound  int
	MinClients    int
	Updates       map[int]ModelUpdate
	RDPBudget     float64
	TargetEpsilon float64
}

var state = &AggregatorState{
	GlobalWeights: make([]float64, 0),
	Updates:       make(map[int]ModelUpdate),
	MinClients:    15, // Wait for 15 out of 20 nodes
	TargetEpsilon: 1.0,
}

// FedAvg computes the weighted average of client updates.
func (s *AggregatorState) FedAvg() {
	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.Updates) < s.MinClients {
		log.Printf("[WARN] Not enough updates for round %d. Have %d, need %d", s.CurrentRound, len(s.Updates), s.MinClients)
		return
	}

	log.Printf("[INFO] Aggregating %d client updates for round %d", len(s.Updates), s.CurrentRound)

	// Initialize global weights based on the shape of the first update
	numWeights := len(s.Updates[0].Weights)
	newGlobal := make([]float64, numWeights)
	totalSamples := 0

	// Weighted Sum
	for _, update := range s.Updates {
		if len(update.Weights) != numWeights {
			log.Printf("[ERROR] Client %d has mismatched weight dimensions", update.ClientID)
			continue
		}
		for i, w := range update.Weights {
			newGlobal[i] += w * float64(update.SampleCount)
		}
		totalSamples += update.SampleCount
	}

	// Normalize
	if totalSamples > 0 {
		for i := range newGlobal {
			newGlobal[i] /= float64(totalSamples)
		}
	}

	s.GlobalWeights = newGlobal
	s.CurrentRound++
	s.Updates = make(map[int]ModelUpdate) // Clear for next round

	log.Printf("[SUCCESS] Round %d aggregated. Total samples: %d", s.CurrentRound-1, totalSamples)
}

// HandleUpdate receives model weights from an edge node.
func HandleUpdate(w http.ResponseWriter, r *http.Request) {
	var update ModelUpdate
	if err := json.NewDecoder(r.Body).Decode(&update); err != nil {
		http.Error(w, "Invalid payload", http.StatusBadRequest)
		return
	}

	state.mu.Lock()
	state.Updates[update.ClientID] = update
	// Simulate RDP accounting step
	state.RDPBudget += 0.02 // Simplified RDP accumulation
	currentEps := state.RDPBudget
	state.mu.Unlock()

	log.Printf("[RECV] Update from Client %d | Samples: %d | Loss: %.4f | Global Epsilon: %.4f", 
		update.ClientID, update.SampleCount, update.LocalLoss, currentEps)

	// Trigger aggregation asynchronously if threshold met
	if len(state.Updates) >= state.MinClients {
		go state.FedAvg()
	}

	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(map[string]string{"status": "received"})
}

// HandleGetGlobalModel serves the latest global model to requesting nodes.
func HandleGetGlobalModel(w http.ResponseWriter, r *http.Request) {
	state.mu.RLock()
	defer state.mu.RUnlock()

	response := map[string]interface{}{
		"round":   state.CurrentRound,
		"weights": state.GlobalWeights,
		"status":  "success",
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(response)
}

func main() {
	port := 8080
	log.Printf("[BOOT] FOGS-FRONTLINE Go Aggregator starting on port %d", port)
	log.Printf("[BOOT] Strategy: FedAvg | Min Clients: %d | DP Target: %.1f", state.MinClients, state.TargetEpsilon)

	http.HandleFunc("/api/v1/update", HandleUpdate)
	http.HandleFunc("/api/v1/global_model", HandleGetGlobalModel)

	server := &http.Server{
		Addr:         fmt.Sprintf(":%d", port),
		ReadTimeout:  10 * time.Second,
		WriteTimeout: 10 * time.Second,
	}

	if err := server.ListenAndServe(); err != nil {
		log.Fatalf("[FATAL] Server failed: %v", err)
	}
}
