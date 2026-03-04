#!/bin/bash
# Compare multi-class vs baseline (binary) training on MVTec-3D AD datasets
# Usage: ./compare_train_multi_class.sh [dataset_name]
# Example: ./compare_train_multi_class.sh bagel

DATASET_NAME=${1:-"bagel"}

echo "=========================================="
echo "Comparing Multi-Class vs Baseline on: ${DATASET_NAME}"
echo "=========================================="

# Create directories
mkdir -p checkpoint_multi_class
mkdir -p checkpoint_multi_class_baseline

echo ""
echo "[1/2] Training BASELINE (Binary) Model..."
echo "------------------------------------------"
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
    --seed 111 2>&1 | tee checkpoint_multi_class_baseline/${DATASET_NAME}_train.log

echo ""
echo "[2/2] Training MULTI-CLASS Model..."
echo "------------------------------------------"
python train_multi_class.py \
    --train_data_path ./data/mvtec_3d_anomaly_detection \
    --save_path ./checkpoint_multi_class/${DATASET_NAME} \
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
    --seed 111 2>&1 | tee checkpoint_multi_class/${DATASET_NAME}_train.log

echo ""
echo "=========================================="
echo "Training Complete!"
echo "=========================================="
echo ""
echo "Baseline checkpoint: checkpoint_multi_class_baseline/${DATASET_NAME}/"
echo "Multi-class checkpoint: checkpoint_multi_class/${DATASET_NAME}/"
echo ""
echo "To test the models, use:"
echo "  python test_multi_class.py --checkpoint_path checkpoint_multi_class_baseline/${DATASET_NAME}/epoch_15.pth --train_dataset_name ${DATASET_NAME}"
echo "  python test_multi_class.py --checkpoint_path checkpoint_multi_class/${DATASET_NAME}/epoch_15.pth --train_dataset_name ${DATASET_NAME}"
