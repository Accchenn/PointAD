# Multi-Class Anomaly Detection Implementation Summary

**Date**: 2026-03-02
**Status**: Implementation Complete
**Reference Plan**: docs/plans/2026-03-02-multi-class-anomaly-detection.md

---

## Overview

Extended PointAD from binary anomaly detection (normal/abnormal) to **multi-class defect type classification** for MVTec-3D AD dataset. The implementation uses **learnable prompts per defect type** (following PointAD's paradigm) instead of fixed prompt ensembles (MultiADS approach).

---

## Files Created/Modified

### New Files Created

| File | Lines | Description |
|------|-------|-------------|
| `configs/mvtec_3d_defect_types.py` | ~70 | Defect type mapping configuration for all 10 MVTec-3D classes |
| `prompts/__init__.py` | ~15 | Prompts module initialization |
| `prompts/prompt_learner_multi_class.py` | ~180 | Multi-class learnable prompt learner |
| `train_multi_class.py` | ~230 | Multi-class training script |
| `test_multi_class.py` | ~300 | Multi-class testing script with per-defect metrics |
| `train_multi_class.sh` | ~25 | Training shell script wrapper |
| `test_multi_class.sh` | ~25 | Testing shell script wrapper |
| `docs/MULTI_CLASS_GUIDE.md` | ~200 | User documentation |

### Modified Files

| File | Changes |
|------|---------|
| `dataset.py` | Added `defect_type` field loading and return |
| `generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_whole.py` | Added `defect_type` field to JSON generation |
| `generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_class_specific.py` | Added `defect_type` field to JSON generation |

---

## Defect Type Mapping

### MVTec-3D AD Classes and Their Defect Types

| Class | Defect Types | Num Classes |
|-------|--------------|-------------|
| bagel | good, contamination, crack, hole | 4 |
| cookie | good, contamination, crack, hole | 4 |
| cable_gland | good, bent, cut, hole, thread | 5 |
| carrot | good, contamination, crack, cut, hole | 5 |
| dowel | good, bent, contamination, cut | 4 |
| foam | good, color, contamination, cut | 4 |
| peach | good, contamination, cut, hole | 4 |
| potato | good, contamination, cut, hole | 4 |
| rope | good, contamination, cut, open | 4 |
| tire | good, contamination, cut, hole | 4 |

### Unique Defect Types (9 total)
1. good (normal)
2. contamination
3. crack
4. hole
5. bent
6. cut
7. thread
8. color
9. open

**Note**: "combined" defect type was intentionally excluded per user requirements.

---

## Architecture

### Binary PointAD (Original)
```
Input → Multi-view Render → CLIP Encoder → Binary Prompts → 2-channel map
       [good, abnormal]                        (normal, abnormal)
```

### Multi-Class PointAD (This Implementation)
```
Input → Multi-view Render → CLIP Encoder → Multi-class Prompts → N-channel map
                                             [good, crack, hole, ...]  (one per defect type)
                                             ↑
                                        Learnable per defect type
```

### Key Design: Learnable Prompts

| Aspect | MultiADS | PointAD Multi-Class (This) |
|--------|----------|----------------------------|
| Prompt Type | Fixed hand-crafted templates | Learnable context vectors |
| Training | Only linear layers | End-to-end prompt learning |
| Optimization | Not applicable | Backprop through prompts |
| Initialization | Manual design | Random initialization (std=0.02) |

---

## Implementation Details

### 1. Defect Type Configuration

```python
# configs/mvtec_3d_defect_types.py
product_type2defect_type_mvtec_3d = {
    'bagel': ['good', 'contamination', 'crack', 'hole'],
    # ... other classes
}

defect_type_to_idx = {
    'good': 0, 'contamination': 1, 'crack': 2, ...
}
```

### 2. Multi-Class Prompt Learner

```python
class AnomalyCLIP_PromptLearner_MultiClass(nn.Module):
    def __init__(self, clip_model, design_details, defect_types):
        # Learnable context for EACH defect type
        self.ctx = nn.Parameter(torch.empty(n_classes, n_ctx, ctx_dim))
        # ... initialization

    def forward(self):
        # Returns prompts for all defect types
        return prompts, tokenized_prompts, compound_prompts_text
```

### 3. Training Pipeline

```python
# For each batch:
# 1. Get multi-class ground truth from defect_type
# 2. Encode image through CLIP
# 3. Get learnable prompts for all defect types
# 4. Compute similarity: (B, num_tokens, n_classes)
# 5. Back-project to 3D
# 6. Multi-class cross-entropy loss
```

### 4. Testing Pipeline

```python
# For each test sample:
# 1. Encode image
# 2. Get text features for all defect types
# 3. Compute per-pixel class probabilities
# 4. Argmax for class prediction
# 5. Sum of abnormal classes for binary anomaly score
```

---

## Metrics Output

### Overall Metrics
- Image-level AUROC (binary: normal vs any abnormal)
- Pixel-level AUROC (binary segmentation)

### Per-Defect-Type Metrics
For each defect type:
- AUROC (one-vs-rest)
- F1 score
- Average Precision (AP)

---

## Usage Commands

### Data Preparation
```bash
# Regenerate dataset JSON with defect_type field
python generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_whole.py
```

### Training
```bash
# Using shell script
./train_multi_class.sh

# Or directly with Python
CUDA_VISIBLE_DEVICES=0 python train_multi_class.py \
    --train_dataset_name bagel \
    --epoch 15 \
    --batch_size 4
```

### Testing
```bash
# Using shell script
./test_multi_class.sh

# Or directly with Python
CUDA_VISIBLE_DEVICES=0 python test_multi_class.py \
    --checkpoint_path ./checkpoint_multi_class/bagel/epoch_15.pth \
    --train_class bagel \
    --test_class null  # all classes
```

---

## Dataset Changes

### New Field in JSON
```json
{
  "d2_img_path": "...",
  "cls_name": "bagel",
  "specie_name": "hole",
  "anomaly": 1,
  "defect_type": "hole",  // NEW FIELD
  ...
}
```

### Dataset Return Dictionary
```python
{
    'img': img,
    'img_mask': img_mask,
    'cls_name': cls_name,
    'anomaly': anomaly,
    'defect_type': defect_type,  # NEW FIELD
    'd2_render_img': d2_render_img,
    ...
}
```

---

## Verification Steps Completed

1. ✅ Defect type configuration imports correctly
2. ✅ Multi-class prompt learner instantiates correctly
3. ✅ Factory function works with product class names
4. ✅ Dataset loads defect_type field
5. ✅ Training script compiles without errors
6. ✅ Testing script compiles without errors
7. ✅ Shell scripts are executable
8. ✅ Dataset JSON regenerated with defect_type

---

## Pending Validation

To fully validate the implementation:

1. **Run Training**: Execute `./train_multi_class.sh` on a GPU
2. **Run Testing**: Execute `./test_multi_class.sh` to evaluate
3. **Verify Metrics**: Check per-defect-type metrics are computed correctly
4. **Visualize Results**: Inspect class prediction maps

---

## Key Differences from MultiADS

1. **Learnable vs Fixed**: This uses learnable prompts optimized during training
2. **2D+3D Hybrid**: Processes both rendered 2D views and 3D point clouds
3. **Multi-scale Features**: Uses CLIP layers [6, 12, 18, 24]
4. **Defect Type Exclusion**: "combined" type excluded per requirements

---

## Notes

- Git commits were skipped due to unconfigured user identity
- All code follows PointAD's existing style and patterns
- The implementation maintains compatibility with existing PointAD components
- No modifications to core AnomalyCLIP_lib were needed

---

## Files Summary

```
configs/
└── mvtec_3d_defect_types.py          # NEW: Defect type mappings

prompts/
├── __init__.py                        # NEW: Module init
└── prompt_learner_multi_class.py     # NEW: Multi-class prompt learner

docs/
├── MULTI_CLASS_GUIDE.md              # NEW: User documentation
└── plans/
    └── 2026-03-02-multi-class-anomaly-detection.md  # Implementation plan

generate_dataset_json/
├── mvtec_3d_anomaly_mvtect_3d_ad_whole.py       # MODIFIED: Added defect_type
└── mvtec_3d_anomaly_mvtect_3d_ad_class_specific.py  # MODIFIED: Added defect_type

dataset.py                             # MODIFIED: Added defect_type loading

train_multi_class.py                   # NEW: Training script
test_multi_class.py                    # NEW: Testing script
train_multi_class.sh                   # NEW: Training wrapper
test_multi_class.sh                    # NEW: Testing wrapper
```

---

## Next Steps for User

1. Configure git user if you want to commit changes
2. Run training on a GPU to validate the pipeline
3. Review and adjust hyperparameters as needed
4. Extend to other defect types if required
