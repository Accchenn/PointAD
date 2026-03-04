#!/bin/bash
export CUDA_VISIBLE_DEVICES=6
# Configuration
OBJ="cookie"
CHECKPOINT="./exps_9_12_4_mv9_mvtec_3d_336_4/${OBJ}/epoch_15.pth"
DATA_PATH="data/mvtec_3d_anomaly_detection"
COMMON_ARGS="--dataset mvtec_pc_3d_rgb --data_path ${DATA_PATH} --checkpoint_path ${CHECKPOINT} --features_list 24 --image_size 336 --depth 9 --n_ctx 12 --t_n_ctx 4 --train_class ${OBJ} --dpam_layer 6 --trigger_layer 12 --keep_rate 0.33 --grid_size 24 --visualize_pruning"

# Create results directory
mkdir -p ./results_pilot_0203_33

echo "Running Pilot Test for ${OBJ}..."

# 1. FastV
echo "----------------------------------------------------------------"
echo "Running FastV..."
SAVE_PATH="./results_pilot_0203_33/fastv"
python test.py ${COMMON_ARGS} --save_path ${SAVE_PATH} --pruning_method fastv > ${SAVE_PATH}.log 2>&1
echo "FastV finished. Log saved to ${SAVE_PATH}.log"

# # 2. HiPrune
# echo "----------------------------------------------------------------"
# echo "Running HiPrune..."
# SAVE_PATH="./results_pilot_0201/hiprune"
# python test.py ${COMMON_ARGS} --save_path ${SAVE_PATH} --pruning_method hiprune > ${SAVE_PATH}.log 2>&1
# echo "HiPrune finished. Log saved to ${SAVE_PATH}.log"

# 3. Random
# echo "----------------------------------------------------------------"
# echo "Running Random..."
# SAVE_PATH="./results_pilot_0201/random"
# python test.py ${COMMON_ARGS} --save_path ${SAVE_PATH} --pruning_method random > ${SAVE_PATH}.log 2>&1
# echo "Random finished. Log saved to ${SAVE_PATH}.log"

# echo "----------------------------------------------------------------"
# echo "All tests finished."
