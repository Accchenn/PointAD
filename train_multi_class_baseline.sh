#!/bin/bash
# Train baseline (binary) model on multi-class dataset for comparison
# Usage: ./train_multi_class_baseline.sh <dataset_name>

DATASET_NAME=${1:-"bagel"}

python train_multi_class_baseline.py \
    --train_data_path ./data/mvtec_3d_anomaly_detection \
    --save_path ./checkpoint_multi_class_baseline/${DATASET_NAME} \
    --dataset mvtec \
    --train_dataset_name ${DATASET_NAME} \
    --depth 9 \
    --n_ctx 12 \
    --t_n_ctx 4 \
    --features_list 6 12 18 24 \
    --epoch 15 \
    --learning_rate 0.001 \
    --batch_size 4 \
    --image_size 336 \
    --point_size 336 \
    --print_freq 1 \
    --save_freq 5 \
    --seed 111
