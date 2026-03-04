#!/bin/bash

export CUDA_VISIBLE_DEVICES=2
# Configuration
OBJ="cookie"
CHECKPOINT="./exps_9_12_4_mv9_mvtec_3d_336_4/${OBJ}/epoch_15.pth"
DATA_PATH="data/mvtec_3d_anomaly_detection"
COMMON_ARGS="--dataset mvtec_pc_3d_rgb --data_path ${DATA_PATH} --checkpoint_path ${CHECKPOINT} --features_list 24 --image_size 336 --depth 9 --n_ctx 12 --t_n_ctx 4 --train_class ${OBJ} --dpam_layer 6 --trigger_layer 12 --keep_rate 0.33 --grid_size 24"

# Create results directory
mkdir -p ./results_pilot

echo "Running HiPrune Only..."
SAVE_PATH="./results_pilot/hiprune_only"
python test.py ${COMMON_ARGS} --save_path ${SAVE_PATH} --pruning_method hiprune > ${SAVE_PATH}.log 2>&1
echo "HiPrune finished. Log saved to ${SAVE_PATH}.log"
