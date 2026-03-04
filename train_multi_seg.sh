#!/bin/bash

# train_multi_seg.sh
# Multi-class SEGMENTATION training for MVTec-3D AD
# Focuses on pixel-level defect type segmentation using Focal Loss only

device=0
dataset="mvtec"
train_data_path="./data/mvtec_3d_anomaly_detection"
train_dataset_name="carrot"
save_path="./checkpoint_multi_seg/${dataset}_${train_dataset_name}"

CUDA_VISIBLE_DEVICES=$device python train_multi_seg.py \
    --train_data_path ${train_data_path} \
    --save_path ${save_path} \
    --dataset ${dataset} \
    --train_dataset_name ${train_dataset_name} \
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
