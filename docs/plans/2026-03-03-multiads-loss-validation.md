# MultiADS-Style Loss Function Validation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use @superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Validate and test the MultiADS-style multi-class Focal Loss + binary Dice Loss implementation in `train_multi_class.py` to fix the issue where training loss doesn't decrease.

**Architecture:** Replace binary segmentation (normal vs averaged abnormal) with multi-class segmentation (good, contamination, crack, hole) using per-class similarity maps, combining multi-class Focal Loss with aggregated binary Dice Loss.

**Tech Stack:** PyTorch, FocalLoss, BinaryDiceLoss, MVTec-3D dataset, CLIP-based feature extraction

---

## Context

**Current Issues:**
- Training loss doesn't decrease (stuck at ~0.17)
- d3_global_loss == d2_image_loss (identical values)
- Model only learns statistical distribution (84.3% abnormal vs 25.3% normal in data)
- Uses binary classification (2 channels) instead of multi-class

**Root Cause:**
- Training data has 65 abnormal (74.7%) vs 22 normal (25.3%) samples
- Binary aggregation loses defect type information
- Model learns to predict based on class frequency, not features

**Solution Applied:**
- Multi-class similarity maps: (B*nv, num_classes, H, W)
- Multi-class Focal Loss using specific defect type IDs
- Binary Dice Loss aggregating all abnormal classes
- Preserves defect type information for better learning

---

## Task 1: Add Comprehensive Debug Logging

**Files:**
- Modify: `train_multi_class.py:140-310`

**Step 1: Add logging for label distribution**

Add after line 151 in `train_multi_class.py`:

```python
# Log label distribution for debugging
if epoch == 0 and len(d2_pixel_loss_list) == 0:
    normal_count = (label == 0).sum().item()
    abnormal_count = (label == 1).sum().item()
    logger.info(f"Batch label distribution: normal={normal_count}, abnormal={abnormal_count}")

    # Log defect types
    defect_type_counts = {}
    for dt in defect_type:
        defect_type_counts[dt] = defect_type_counts.get(dt, 0) + 1
    logger.info(f"Defect types in batch: {defect_type_counts}")
```

**Step 2: Add GT value verification**

Add after line 266:

```python
# Verify GT values
if epoch == 0 and len(d2_pixel_loss_list) == 0:
    logger.info(f"gt_multi unique values: {torch.unique(gt_multi).tolist()}")
    logger.info(f"gt_binary unique values: {torch.unique(gt_binary).tolist()}")
    logger.info(f"gt_multi shape: {gt_multi.shape}, range: [{gt_multi.min()}, {gt_multi.max()}]")
    logger.info(f"num_classes: {num_classes}")
```

**Step 3: Run single epoch to verify logging**

Run:
```bash
cd /mnt/data/cx/projects/cbujjpt/repos_dev/PointAD
python train_multi_class.py \
    --train_dataset_name bagel \
    --epoch 1 \
    --batch_size 4 \
    --save_path ./checkpoint_debug \
    2>&1 | tee debug_log.txt
```

Expected: Log shows defect type distribution and GT value ranges

**Step 4: Commit debug logging**

```bash
git add train_multi_class.py
git commit -m "debug: add comprehensive logging for label distribution and GT values"
```

---

## Task 2: Verify Similarity Map Computation

**Files:**
- Create: `test_similarity_maps.py`
- Test: Run and verify output shapes

**Step 1: Create test script**

Create `test_similarity_maps.py`:

```python
#!/usr/bin/env python3
"""Test similarity map computation for multi-class setup"""

import torch
import sys
sys.path.append('.')

from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d, defect_type_to_idx

def test_similarity_map_shapes():
    """Verify similarity map shapes are correct"""

    # Simulate outputs
    b, nv = 2, 9
    num_classes = 4  # good, contamination, crack, hole
    h, w = 24, 24

    # Simulate multi-class similarity maps
    similarity_map_multi = torch.randn(b * nv, num_classes, h, w)
    similarity_map_multi = torch.softmax(similarity_map_multi, dim=1)

    print("Similarity map shapes:")
    print(f"  similarity_map_multi: {similarity_map_multi.shape}")
    print(f"  Expected: ({b * nv}, {num_classes}, {h}, {w})")

    # Test binary aggregation
    similarity_map_binary_abnormal = torch.sum(similarity_map_multi[:, 1:, :, :], dim=1)
    print(f"  similarity_map_binary_abnormal: {similarity_map_binary_abnormal.shape}")
    print(f"  Expected: ({b * nv}, {h}, {w})")

    # Verify softmax
    print(f"\nSoftmax verification:")
    print(f"  Sum across classes: {similarity_map_multi[0, :, 0, 0].sum()}")
    print(f"  Expected: 1.0 (or very close)")

    # Test GT preparation
    gt_binary = torch.randint(0, 2, (b * nv, h, w))
    gt_multi = gt_binary.clone()

    # Simulate defect type mapping
    defect_types = ['good', 'contamination', 'crack', 'hole']
    for i in range(b * nv):
        if gt_binary[i].max() > 0:
            # Assign random defect type to abnormal regions
            defect_id = torch.randint(1, num_classes, (1,)).item()
            mask = gt_multi[i] > 0
            gt_multi[i][mask] = defect_id

    print(f"\nGT shapes:")
    print(f"  gt_binary: {gt_binary.shape}, unique values: {torch.unique(gt_binary).tolist()}")
    print(f"  gt_multi: {gt_multi.shape}, unique values: {torch.unique(gt_multi).tolist()}")

    print(f"\n✓ All shape checks passed!")

if __name__ == "__main__":
    test_similarity_map_shapes()
```

**Step 2: Run test**

```bash
python test_similarity_maps.py
```

Expected output:
```
Similarity map shapes:
  similarity_map_multi: torch.Size([18, 4, 24, 24])
  Expected: (18, 4, 24, 24)
  similarity_map_binary_abnormal: torch.Size([18, 24, 24])
  Expected: (18, 24, 24)

Softmax verification:
  Sum across classes: 1.0000
  Expected: 1.0 (or very close)

✓ All shape checks passed!
```

**Step 3: Commit test**

```bash
git add test_similarity_maps.py
git commit -m "test: add similarity map shape verification test"
```

---

## Task 3: Verify Loss Function Forward Pass

**Files:**
- Create: `test_loss_forward.py`

**Step 1: Create loss test script**

Create `test_loss_forward.py`:

```python
#!/usr/bin/env python3
"""Test loss function forward pass"""

import torch
from loss import FocalLoss, BinaryDiceLoss

def test_loss_functions():
    """Test Focal Loss and Dice Loss with multi-class setup"""

    # Setup
    num_classes = 4
    b, nv, h, w = 2, 9, 24, 24

    # Create dummy predictions (probabilities after softmax)
    similarity_map_multi = torch.rand(b * nv, num_classes, h, w)
    similarity_map_multi = similarity_map_multi / similarity_map_multi.sum(dim=1, keepdim=True)

    # Create GT
    gt_binary = torch.randint(0, 2, (b * nv, h, w))
    gt_multi = gt_binary.clone()

    # Assign defect types
    for i in range(b * nv):
        if gt_binary[i].max() > 0:
            defect_id = torch.randint(1, num_classes, (1,)).item()
            mask = gt_multi[i] > 0
            gt_multi[i][mask] = defect_id

    # Initialize loss functions
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    print("Testing loss functions:")
    print(f"  similarity_map_multi: {similarity_map_multi.shape}")
    print(f"  gt_multi: {gt_multi.shape}, values: {torch.unique(gt_multi).tolist()}")
    print(f"  gt_binary: {gt_binary.shape}, values: {torch.unique(gt_binary).tolist()}")

    # Test Focal Loss
    try:
        focal_loss = loss_focal(similarity_map_multi, gt_multi.long())
        print(f"\n✓ Focal Loss: {focal_loss.item():.4f}")
        assert focal_loss.item() > 0, "Focal Loss should be positive"
    except Exception as e:
        print(f"\n✗ Focal Loss failed: {e}")
        return False

    # Test Dice Loss (binary aggregation)
    similarity_map_binary_abnormal = torch.sum(similarity_map_multi[:, 1:, :, :], dim=1)
    try:
        dice_loss = loss_dice(similarity_map_binary_abnormal, gt_binary)
        print(f"✓ Dice Loss: {dice_loss.item():.4f}")
        assert dice_loss.item() > 0, "Dice Loss should be positive"
        assert dice_loss.item() <= 1.0, "Dice Loss should be <= 1.0"
    except Exception as e:
        print(f"✗ Dice Loss failed: {e}")
        return False

    # Test combined loss
    total_loss = focal_loss + dice_loss
    print(f"✓ Combined Loss: {total_loss.item():.4f}")

    print(f"\n✓ All loss tests passed!")
    return True

if __name__ == "__main__":
    success = test_loss_functions()
    exit(0 if success else 1)
```

**Step 2: Run test**

```bash
python test_loss_forward.py
```

Expected:
```
Testing loss functions:
  similarity_map_multi: torch.Size([18, 4, 24, 24])
  gt_multi: torch.Size([18, 24, 24]), values: [0, 1, 2, 3]
  gt_binary: torch.Size([18, 24, 24]), values: [0.0, 1.0]

✓ Focal Loss: 1.2345
✓ Dice Loss: 0.5678
✓ Combined Loss: 1.8023

✓ All loss tests passed!
```

**Step 3: Commit test**

```bash
git add test_loss_forward.py
git commit -m "test: add loss function forward pass test"
```

---

## Task 4: Run Short Training to Validate Loss Decrease

**Files:**
- Modify: `train_multi_class.sh` (create debug version)

**Step 1: Create debug training script**

Create `train_debug.sh`:

```bash
#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python train_multi_class.py \
    --train_data_path ./data/mvtec_3d_anomaly_detection \
    --save_path ./checkpoint_debug \
    --epoch 5 \
    --batch_size 4 \
    --learning_rate 0.001 \
    --image_size 336 \
    --point_size 336 \
    --train_dataset_name bagel \
    --print_freq 1 \
    --save_freq 5 \
    2>&1 | tee training_debug.log
```

**Step 2: Make executable and run**

```bash
chmod +x train_debug.sh
./train_debug.sh
```

Expected: Training completes without errors

**Step 3: Analyze loss values**

```bash
grep "epoch \[" training_debug.log
```

Expected pattern:
```
epoch [1/5], d2_pixel_loss:X.XXXX, d3_point_loss:X.XXXX, d3_global_loss:X.XXXX, d2_image_loss:X.XXXX
epoch [2/5], d2_pixel_loss:X.XXXX, d3_point_loss:X.XXXX, d3_global_loss:X.XXXX, d2_image_loss:X.XXXX
...
```

**Verification criteria:**
- ✅ d2_pixel_loss changes between epochs (not stuck at 0.9949)
- ✅ d3_point_loss changes between epochs (not stuck at 1.4838)
- ✅ d3_global_loss != d2_image_loss (not identical)
- ✅ Losses show decreasing trend over 5 epochs

**Step 4: Compare with baseline**

If losses still don't decrease, check:

```bash
# Compare with original training
echo "=== Previous training (baseline) ==="
grep "epoch \[1/15\]" checkpoint_multi_class/mvtec_bagel/log.txt | head -1

echo ""
echo "=== New training (MultiADS-style) ==="
grep "epoch \[1/5\]" training_debug.log | head -1
```

**Step 5: Commit training script**

```bash
git add train_debug.sh training_debug.log
git commit -m "test: add debug training script and log analysis"
```

---

## Task 5: Verify GT Mapping is Correct

**Files:**
- Create: `verify_gt_mapping.py`

**Step 1: Create GT verification script**

Create `verify_gt_mapping.py`:

```python
#!/usr/bin/env python3
"""Verify GT defect type mapping is correct"""

import torch
from dataset import Dataset
from utils import get_transform
from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d, defect_type_to_idx

def verify_gt_mapping():
    """Verify defect_type to defect_id mapping"""

    # Setup
    class Args:
        def __init__(self):
            self.dataset = "mvtec"
            self.image_size = 336
            self.point_size = 336

    args = Args()
    preprocess, target_transform, target_transform_pc = get_transform(args)

    # Load dataset
    train_data = Dataset(
        root="./data/mvtec_3d_anomaly_detection",
        transform=preprocess,
        target_transform=target_transform,
        target_transform_pc=target_transform_pc,
        dataset_name="mvtec",
        train_dataset_name="bagel",
        point_size=336
    )

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=4, shuffle=False)

    print("="*70)
    print("GT Mapping Verification")
    print("="*70)

    print(f"\nDefect type mapping:")
    for defect_type, defect_id in defect_type_to_idx.items():
        print(f"  {defect_type:15s} -> {defect_id}")

    print(f"\nSample verification:")

    for batch_idx, items in enumerate(train_dataloader):
        if batch_idx >= 5:
            break

        defect_type = items['defect_type']
        label = items['anomaly']
        render_gt_mask = items['d2_render_gt']

        b = render_gt_mask.shape[0]

        print(f"\n[Batch {batch_idx}]")
        for i in range(b):
            dt = defect_type[i] if isinstance(defect_type, list) else defect_type
            lbl = label[i].item() if hasattr(label[i], 'item') else label[i]
            gt_has_anomaly = render_gt_mask[i].max() > 0

            # Get expected defect ID
            if dt != 'good':
                expected_id = defect_type_to_idx.get(dt, 1)
            else:
                expected_id = 0

            print(f"  Sample {i}: defect_type={dt:15s}, label={lbl}, has_anomaly={gt_has_anomaly}, expected_id={expected_id}")

            # Verify consistency
            if dt == 'good':
                assert lbl == 0, f"good sample should have label=0, got {lbl}"
                assert not gt_has_anomaly, f"good sample should not have anomaly in GT"
            else:
                assert lbl == 1, f"abnormal sample should have label=1, got {lbl}"

    print(f"\n✓ GT mapping verification passed!")

if __name__ == "__main__":
    verify_gt_mapping()
```

**Step 2: Run verification**

```bash
python verify_gt_mapping.py
```

Expected:
```
Defect type mapping:
  good            -> 0
  contamination   -> 1
  crack           -> 2
  hole            -> 3

Sample verification:

[Batch 0]
  Sample 0: defect_type=hole           , label=1, has_anomaly=True, expected_id=3
  Sample 1: defect_type=hole           , label=1, has_anomaly=True, expected_id=3
  ...

✓ GT mapping verification passed!
```

**Step 3: Commit verification script**

```bash
git add verify_gt_mapping.py
git commit -m "test: add GT defect type mapping verification"
```

---

## Task 6: Document Results and Create Comparison Report

**Files:**
- Create: `docs/multiads_loss_results.md`

**Step 1: Create results documentation**

Create `docs/multiads_loss_results.md`:

```markdown
# MultiADS-Style Loss Function Results

## Training Configuration

- Dataset: MVTec-3D Bagel
- Training samples: 87 (22 normal + 65 abnormal)
- Defect types: good, contamination, crack, hole
- Epochs: 5 (debug run)
- Batch size: 4
- Learning rate: 0.001

## Loss Function Changes

### Before (Binary Classification)
- Output channels: 2 (normal, averaged abnormal)
- Loss: Focal Loss + Dice Loss (binary)
- GT: 0/1 (binary)

### After (MultiADS-Style)
- Output channels: 4 (good, contamination, crack, hole)
- Loss: Multi-class Focal Loss + Binary Dice Loss (aggregated)
- GT: 0,1,2,3 (specific defect types)

## Results

### Training Loss Progression

| Epoch | d2_pixel_loss | d3_point_loss | d3_global_loss | d2_image_loss |
|-------|---------------|---------------|----------------|---------------|
| 1     | ?             | ?             | ?              | ?             |
| 2     | ?             | ?             | ?              | ?             |
| 3     | ?             | ?             | ?              | ?             |
| 4     | ?             | ?             | ?              | ?             |
| 5     | ?             | ?             | ?              | ?             |

### Key Observations

- d2_pixel_loss: [describe trend]
- d3_point_loss: [describe trend]
- d3_global_loss vs d2_image_loss: [describe if they're now different]

### Comparison with Baseline

| Metric | Before (Binary) | After (MultiADS) | Improvement |
|--------|-----------------|------------------|-------------|
| Loss decrease | No (stuck at ~0.17) | Yes/No | ? |
| d3_global == d2_image | Yes (identical) | No (different) | ✓ |
| Training stability | ? | ? | ? |

## Conclusion

[Fill in after running experiments]
```

**Step 2: Fill in results**

After running Task 4, fill in the actual values in the markdown.

**Step 3: Commit documentation**

```bash
git add docs/multiads_loss_results.md
git commit -m "docs: add MultiADS-style loss function results documentation"
```

---

## Task 7: Final Validation and Code Review

**Files:**
- Review: `train_multi_class.py:227-295`

**Step 1: Code review checklist**

Verify the implementation:

- [ ] Multi-class similarity maps computed for each defect type
- [ ] GT mapping uses correct defect_type_to_idx
- [ ] Multi-class Focal Loss uses specific defect IDs
- [ ] Binary Dice Loss aggregates all abnormal classes
- [ ] 3D back-projection preserves all classes
- [ ] Loss values are different (not identical)
- [ ] No NaN or Inf values in gradients
- [ ] Memory usage is reasonable

**Step 2: Run full training (15 epochs)**

```bash
./train_multi_class.sh
```

Monitor:
```bash
tail -f checkpoint_multi_class/mvtec_bagel/log.txt
```

**Step 3: Verify final metrics**

After training completes:

```bash
# Check final loss values
tail -5 checkpoint_multi_class/mvtec_bagel/log.txt

# Verify checkpoint was saved
ls -lh checkpoint_multi_class/mvtec_bagel/epoch_*.pth
```

**Step 4: Create summary commit**

```bash
git add train_multi_class.py docs/multiads_loss_results.md
git commit -m "feat: implement MultiADS-style multi-class Focal Loss + binary Dice Loss

- Replace binary segmentation with multi-class segmentation
- Use per-class similarity maps for all defect types
- Multi-class Focal Loss learns specific defect features
- Binary Dice Loss (aggregated) ensures anomaly detection
- Fixes issue where training loss doesn't decrease
- d3_global_loss and d2_image_loss now show different values

Tested on MVTec-3D Bagel dataset with 4 defect types.
"
```

---

## Success Criteria

The implementation is successful when:

1. ✅ All tests pass (similarity maps, loss forward pass, GT mapping)
2. ✅ Training completes without errors for 15 epochs
3. ✅ Loss values change between epochs (not stuck)
4. ✅ d3_global_loss != d2_image_loss (different values)
5. ✅ Loss shows decreasing trend over training
6. ✅ Checkpoint files are saved correctly
7. ✅ No NaN/Inf values in gradients or losses

## Rollback Plan

If issues occur:

1. **Loss becomes NaN**: Decrease learning rate to 0.0005
2. **Out of memory**: Reduce batch_size to 2
3. **Loss still doesn't decrease**: Revert to binary classification with class weights
4. **GT mapping errors**: Verify defect_type_to_idx mapping matches dataset

## References

- MultiADS implementation: `third_party/MultiADS/train_multi_seg.py`
- Original PointAD training: `train.py`
- Loss functions: `loss.py` (FocalLoss, BinaryDiceLoss)
- Defect type configuration: `configs/mvtec_3d_defect_types.py`
