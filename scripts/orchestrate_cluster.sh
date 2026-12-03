#!/usr/bin/env bash
# =============================================================================
# FOGS-FRONTLINE - Cluster Orchestration Script
# Spins up the Aggregator + 20 Edge Nodes using Docker Compose.
# =============================================================================

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}====================================================${NC}"
echo -e "${BLUE}   FOGS-FRONTLINE: Federated Cluster Orchestration  ${NC}"
echo -e "${BLUE}====================================================${NC}"

# 1. Check prerequisites
if ! command -v docker &> /dev/null; then
    echo -e "${RED}[ERROR] Docker is not installed. Please install Docker first.${NC}"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo -e "${RED}[ERROR] docker-compose is not installed.${NC}"
    exit 1
fi

# 2. Ensure data exists
if [ ! -f "data/processed/train.parquet" ]; then
    echo -e "${YELLOW}[WARN] Processed dataset not found. Generating toy dataset...${NC}"
    python -m src.data_generation.toy_dataset_generator \
        --output-dir data/toy_dataset --n-records 30000 --seed 42
    python scripts/run_full_pipeline.py --dataset toy --stage preprocess
fi

# 3. Build images
echo -e "${GREEN}[INFO] Building Docker images...${NC}"
docker-compose -f docker/docker-compose.cluster.yml build

# 4. Start the cluster
echo -e "${GREEN}[INFO] Starting Aggregator and 20 Edge Nodes...${NC}"
docker-compose -f docker/docker-compose.cluster.yml up -d

# 5. Monitor
echo -e "${BLUE}====================================================${NC}"
echo -e "${GREEN}[SUCCESS] Cluster is running!${NC}"
echo -e "Monitor logs with: ${YELLOW}docker-compose -f docker/docker-compose.cluster.yml logs -f${NC}"
echo -e "Stop cluster with: ${YELLOW}docker-compose -f docker/docker-compose.cluster.yml down${NC}"
echo -e "${BLUE}====================================================${NC}"

# Display aggregator logs for the first few seconds
sleep 3
docker logs fml_aggregator
