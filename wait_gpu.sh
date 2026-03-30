#!/bin/bash

# Configuration
THRESHOLD_MEM=1000 # Memory usage in MB below which a GPU is considered idle
THRESHOLD_UTIL=10  # Utilization in % below which a GPU is considered idle
TARGET_GPUS=4
CHECK_INTERVAL=30  # Seconds between checks

COMMAND="python rl.py config=configs/rl_trado_with_value.yaml rollout.tensor_parallel_size=1"
OUTPUT_FILE="output_sdar.txt"

echo "Monitoring for $TARGET_GPUS idle GPUs..."

while true; do
    # Get indices of idle GPUs
    # Uses nvidia-smi query, filters by memory and utilization thresholds, and selects first TARGET_GPUS
    mapfile -t IDLE_GPUS < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v mem_t=$THRESHOLD_MEM -v util_t=$THRESHOLD_UTIL '$2 < mem_t && $3 < util_t {print $1}')
    
    NUM_IDLE=${#IDLE_GPUS[@]}
    
    if [ $NUM_IDLE -ge $TARGET_GPUS ]; then
        # Take the first 4 idle GPUs
        SELECTED_GPUS=$(IFS=,; echo "${IDLE_GPUS[*]:0:$TARGET_GPUS}")
        
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Found $NUM_IDLE idle GPUs. Selected: $SELECTED_GPUS"
        echo "Running: CUDA_VISIBLE_DEVICES=$SELECTED_GPUS $COMMAND > $OUTPUT_FILE"
        
        CUDA_VISIBLE_DEVICES=$SELECTED_GPUS $COMMAND > "$OUTPUT_FILE"
        break
    else
        echo -ne "[$(date '+%Y-%m-%d %H:%M:%S')] Idle GPUs: $NUM_IDLE/$TARGET_GPUS. Retrying in ${CHECK_INTERVAL}s...\r"
        sleep $CHECK_INTERVAL
    fi
done
