# Multi-Class vs Baseline Comparison Guide

This document explains how to compare the original PointAD prompt design with the multi-class extension.

## Overview

| Script | Prompt Design | Classification | Use Case |
|--------|--------------|----------------|----------|
| `train_multi_class.py` | Multi-class learnable prompts | N+1 classes (good + N defects) | Distinguish specific defect types |
| `train_multi_class_baseline.py` | Binary learnable prompts (original) | 2 classes (normal vs abnormal) | Traditional anomaly detection |

## Prompt Design Comparison

### 1. Original PointAD (Binary) - `train_multi_class_baseline.py`

```python
# State definitions
state_normal_list = ["{}"]           # -> "object"
state_anomaly_list = ["damaged {}"]  # -> "damaged object"

# Learnable parameters
ctx_pos: (1, 1, 12, 768)   # 12 learnable tokens for normal
ctx_neg: (1, 1, 12, 768)   # 12 learnable tokens for abnormal

# Generated prompts
"X X X X X X X X X X X X object."
"X X X X X X X X X X X X damaged object."
```

**Characteristics:**
- 2 learnable prompts (normal + abnormal)
- All defect types treated as single "abnormal" class
- Uses Cross Entropy loss for image-level classification

### 2. Multi-Class Extension - `train_multi_class.py`

```python
# Defect types for "bagel"
defect_types = ['good', 'contamination', 'crack', 'hole']

# Learnable parameters
ctx: (4, 12, 768)   # 4 classes × 12 learnable tokens

# Generated prompts
"X X X X X X X X X X X X good."
"X X X X X X X X X X X X contamination."
"X X X X X X X X X X X X crack."
"X X X X X X X X X X X X hole."
```

**Characteristics:**
- N+1 learnable prompts (one per class)
- Distinguishes between specific defect types
- Uses Dice Loss for image-level classification

## Running Comparison Experiments

### Step 1: Train Baseline (Binary) Model

```bash
# For bagel dataset
./train_multi_class_baseline.sh bagel

# Or directly with Python
python train_multi_class_baseline.py \
    --train_dataset_name bagel \
    --save_path ./checkpoint_multi_class_baseline/bagel \
    --epoch 15
```

### Step 2: Train Multi-Class Model

```bash
# For bagel dataset
python train_multi_class.py \
    --train_dataset_name bagel \
    --save_path ./checkpoint_multi_class/bagel \
    --epoch 15
```

### Step 3: Evaluate Both Models

Use `test_multi_class.py` for both models. The test script will:
- For baseline: Report binary anomaly detection metrics
- For multi-class: Report per-class metrics and confusion matrix

## Expected Differences

| Aspect | Baseline (Binary) | Multi-Class |
|--------|------------------|-------------|
| **Prompt parameters** | ~18K (2×12×768) | ~36K (4×12×768) for bagel |
| **Image-level loss** | Cross Entropy | Dice Loss |
| **Defect awareness** | No | Yes (can distinguish crack vs hole) |
| **Training speed** | Faster | Slightly slower |
| **Segmentation** | Both use same Focal + Dice loss | Both use same Focal + Dice loss |

## When to Use Which

### Use Baseline (`train_multi_class_baseline.py`) when:
- You only need to detect IF there's an anomaly
- You don't care about WHAT type of defect
- You want simpler, faster training
- You're comparing against traditional anomaly detection methods

### Use Multi-Class (`train_multi_class.py`) when:
- You need to identify specific defect types
- You want per-defect-type performance analysis
- You're building a diagnostic system
- You have enough training data for each defect type

## File Structure

```
.
├── train_multi_class.py              # Multi-class version
├── train_multi_class_baseline.py     # Binary baseline version (this file)
├── train_multi_class.sh              # Run script for multi-class
├── train_multi_class_baseline.sh     # Run script for baseline
├── prompts/
│   ├── prompt_learner_multi_class.py # Multi-class prompt learner
│   └── __init__.py
├── prompt_ensemble.py                # Original binary prompt learner
└── COMPARE_MULTI_CLASS.md            # This file
```

## Notes

1. Both scripts use the **same dataset** (`Dataset` class from `dataset.py`)
2. Both scripts use the **same loss functions** for segmentation (Focal + Dice)
3. The key difference is in **prompt design** and **image-level classification loss**
4. For fair comparison, keep hyperparameters consistent (learning rate, batch size, epochs)
