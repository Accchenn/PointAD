#!/bin/bash
export CUDA_VISIBLE_DEVICES=7

# Configuration
OBJ="cookie"
CHECKPOINT="./exps_9_12_4_mv9_mvtec_3d_336_4/${OBJ}/epoch_15.pth"
DATA_PATH="data/mvtec_3d_anomaly_detection"
SAVE_PATH="./results_no_pruning"

# Create results directory
mkdir -p ${SAVE_PATH}

echo "Running Full Test (No Pruning) for ${OBJ}..."

# Run test.py without pruning arguments
python test.py \
    --dataset mvtec_pc_3d_rgb \
    --data_path ${DATA_PATH} \
    --checkpoint_path ${CHECKPOINT} \
    --features_list 24 \
    --image_size 336 \
    --depth 9 \
    --n_ctx 12 \
    --t_n_ctx 4 \
    --train_class ${OBJ} \
    --dpam_layer 6 \
    --save_path ${SAVE_PATH} \
    --metrics image-pixel-level \
    --sigma 4

echo "----------------------------------------------------------------"
echo "Test finished. Results saved to ${SAVE_PATH}"
