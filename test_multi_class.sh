#!/bin/bash

# test_multi_class.sh
# Multi-class anomaly detection testing for MVTec-3D AD

device=0
dataset="mvtec"
data_path="./data/mvtec_3d_anomaly_detection"
checkpoint_path="./checkpoint_multi_class/${dataset}_bagel/epoch_15.pth"
save_path="./results_multi_class/${dataset}_bagel"
train_class="bagel"

CUDA_VISIBLE_DEVICES=$device python test_multi_class.py \
    --data_path ${data_path} \
    --save_path ${save_path} \
    --checkpoint_path ${checkpoint_path} \
    --dataset ${dataset} \
    --features_list 6 12 18 24 \
    --image_size 336 \
    --depth 9 \
    --n_ctx 12 \
    --t_n_ctx 4 \
    --sigma 4 \
    --train_class ${train_class} \
    --test_class null \
    --point_size 336 \
    --dpam_layer 20 \
    --seed 111
