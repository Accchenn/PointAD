# Multi-Class Anomaly Detection for PointAD

## Overview

This implementation extends PointAD's binary anomaly detection (normal/abnormal) to support **multi-class defect type classification** for 3D point cloud data. It can identify specific defect types (e.g., crack, hole, contamination) for each 3D point.

## Key Features

- **Multi-class defect classification**: Predict specific defect types instead of binary normal/abnormal
- **Learnable prompts per defect type**: Each defect type has its own learnable context vectors optimized during training
- **Per-defect metrics**: AUROC, F1, AP computed for each defect type
- **Compatible with existing PointAD pipeline**: Uses same data format and model architecture

## Architecture Differences

### Binary PointAD (Original)
```
Input 3D Point Cloud → Multi-view Rendering → CLIP Encoder
                                               ↓
                              Binary Prompts: [good, abnormal]
                                               ↓
                               2-channel similarity map
```

### Multi-Class PointAD (This Implementation)
```
Input 3D Point Cloud → Multi-view Rendering → CLIP Encoder
                                               ↓
                  Multi-class Prompts: [good, crack, hole, ...]
                               (Learnable per defect type)
                                               ↓
                          N-channel similarity map
```

## Key Design Decision: Learnable vs Fixed Prompts

This implementation uses **learnable prompts** (PointAD style) instead of fixed prompt ensembles (MultiADS style):

| Aspect | MultiADS | PointAD Multi-Class (This) |
|--------|----------|----------------------------|
| Prompts | Fixed hand-crafted templates | Learnable context vectors |
| Training | Only linear layers | End-to-end prompt learning |
| Modality | 2D images only | 2D + 3D hybrid |
| Features | Single-scale | Multi-scale features |

## MVTec-3D AD Defect Types

The implementation supports 9 unique defect types (excluding "combined"):

| Class | Defect Types |
|-------|--------------|
| bagel | good, contamination, crack, hole |
| cookie | good, contamination, crack, hole |
| cable_gland | good, bent, cut, hole, thread |
| carrot | good, contamination, crack, cut, hole |
| dowel | good, bent, contamination, cut |
| foam | good, color, contamination, cut |
| peach | good, contamination, cut, hole |
| potato | good, contamination, cut, hole |
| rope | good, contamination, cut, open |
| tire | good, contamination, cut, hole |

**Total unique defect types**: 9 (contamination, crack, hole, bent, cut, thread, color, open)

## File Structure

```
PointAD/
├── configs/
│   └── mvtec_3d_defect_types.py       # Defect type mappings
├── prompts/
│   ├── __init__.py
│   └── prompt_learner_multi_class.py  # Multi-class learnable prompt learner
├── train_multi_class.py                # Multi-class training script
├── test_multi_class.py                 # Multi-class testing script
├── train_multi_class.sh                # Training shell script
└── test_multi_class.sh                 # Testing shell script
```

## Usage

### 1. Prepare Data

First, ensure your dataset JSON includes `defect_type` field:

```bash
cd generate_dataset_json
python mvtec_3d_anomaly_mvtect_3d_ad_whole.py
```

### 2. Train a Model

Train on a specific product class (e.g., bagel):

```bash
./train_multi_class.sh
```

Or with custom parameters:

```bash
CUDA_VISIBLE_DEVICES=0 python train_multi_class.py \
    --train_data_path ./data/mvtec_3d_anomaly_detection \
    --save_path ./checkpoint_multi_class/bagel \
    --dataset mvtec \
    --train_dataset_name bagel \
    --depth 9 \
    --n_ctx 12 \
    --t_n_ctx 4 \
    --features_list 6 12 18 24 \
    --epoch 15 \
    --batch_size 4
```

### 3. Test the Model

```bash
./test_multi_class.sh
```

Or with custom parameters:

```bash
CUDA_VISIBLE_DEVICES=0 python test_multi_class.py \
    --data_path ./data/mvtec_3d_anomaly_detection \
    --save_path ./results_multi_class/bagel \
    --checkpoint_path ./checkpoint_multi_class/bagel/epoch_15.pth \
    --train_class bagel \
    --test_class null  # null for all classes, or specific class name
```

## Output Metrics

### Overall Metrics
- Image-level AUROC: Binary classification (normal vs any abnormal)
- Pixel-level AUROC: Pixel-wise binary segmentation

### Per-Defect-Type Metrics
For each defect type:
- **AUROC**: Area under ROC curve (one-vs-rest)
- **F1**: F1 score at threshold 0.5
- **AP**: Average Precision

Example output:
```
=== Overall Metrics ===
| objects   |   image_auroc |   pixel_auroc |
|-----------|--------------|--------------|
| bagel     |         95.2 |         88.5 |
| cookie    |         93.1 |         85.2 |
| mean      |         94.2 |         86.9 |

=== Per-Defect-Type Metrics ===
| defect        |   auroc |     f1 |     ap |
|---------------|---------|--------|--------|
| contamination |    92.5 |   85.3 |   88.1 |
| crack         |    89.2 |   82.1 |   85.7 |
| hole          |    90.8 |   84.5 |   87.2 |
```

## API Reference

### Defect Type Configuration

```python
from configs.mvtec_3d_defect_types import (
    product_type2defect_type_mvtec_3d,
    defect_type_to_idx,
    get_product_defect_types
)

# Get defect types for a product
defects = get_product_defect_types('bagel')
# Returns: ['good', 'contamination', 'crack', 'hole']

# Get index for a defect type
idx = defect_type_to_idx['crack']  # Returns: 2
```

### Multi-Class Prompt Learner

```python
from prompts.prompt_learner_multi_class import create_multi_class_prompt_learner
import AnomalyCLIP_lib

device = 'cuda'
model, _ = AnomalyCLIP_lib.load('ViT-L/14@336px', device=device)

design_details = {
    'Prompt_length': 12,
    'learnabel_text_embedding_depth': 9,
    'learnabel_text_embedding_length': 4
}

# Create prompt learner for specific product class
prompt_learner = create_multi_class_prompt_learner(
    model.to('cpu'),
    design_details,
    'bagel'  # Product class name
)
prompt_learner.to(device)

# Forward pass
prompts, tokenized_prompts, compound_prompts = prompt_learner()
# prompts shape: (n_classes, seq_len, embed_dim)
```

## Troubleshooting

### Issue: KeyError during training
**Cause**: Dataset JSON doesn't include `defect_type` field
**Fix**: Regenerate dataset JSON with updated script

### Issue: CUDA out of memory
**Fix**: Reduce `--batch_size` or `--image_size`

### Issue: Low per-defect metrics
**Cause**: Class imbalance in training data
**Fix**: Use weighted loss or collect more training samples

## Implementation Notes

1. **"combined" defect type excluded**: Per user requirements, the combined defect type is not included. Each defect is classified separately.

2. **Learnable prompt advantage**: Unlike MultiADS which uses fixed templates, our prompts are optimized end-to-end, adapting to the data distribution.

3. **Multi-scale features**: The implementation uses multiple CLIP layers (6, 12, 18, 24) for robust feature extraction.

4. **Zero-shot capability**: While not fully explored, the architecture supports zero-shot transfer to unseen defect types.

## References

- Original PointAD: [NeurIPS 2024](https://openaccess.thecvf.com/content/CVPR2022/html/Meng_Road_Extraction_From_Remote_Sensing_Images_CVPR_2022_paper.html)
- MultiADS: [Multi-class anomaly detection framework](https://github.com/)
- MVTec-3D AD Dataset: [Link to dataset]
