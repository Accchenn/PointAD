# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PointAD is a zero-shot 3D anomaly detection framework that comprehends 3D anomalies from both points and pixels. It uses CLIP's vision encoder with learnable prompts to detect anomalies in 3D point clouds and 2D rendered images, achieving cross-dataset generalization without target training samples.

**Key Research Paper:** PointAD: Comprehending 3D Anomalies from Points and Pixels for Zero-shot 3D Anomaly Detection (NeurIPS 2024)

## Architecture

### Core Components

1. **AnomalyCLIP_lib/** - Modified CLIP implementation for anomaly detection
   - `AnomalyCLIP.py` - Main model with vision encoder (ViT-L/14@336px) and prompt learning
   - `CLIP.py` - Base CLIP model with Vision Transformer and ResNet components
   - `model_load.py` - Model loading utilities
   - `pruning/` - Attention pruning utilities for reducing redundant tokens

2. **Training Pipeline** (`train.py`, `train_multi_class.py`)
   - **Binary mode** (`train.py`): Hybrid representation learning optimizing both 2D and 3D prompts
   - **Multi-class mode** (`train_multi_class.py`): Per-defect-type classification with learnable prompts
   - Multi-view rendering with point-to-pixel correspondence (`d2_3d_cor`)
   - Joint optimization of point and pixel representations
   - Uses `back_to_3d()` function to project 2D features back to 3D space

3. **Testing Pipeline** (`test.py`, `test_only_point.py`, `test_multi_class.py`)
   - Zero-shot evaluation on unseen classes/datasets
   - Multi-modal anomaly score integration (point-only, color, integrated)
   - PRO (Per-Region Overlap) and AUROC metrics via `metrics.py`
   - **Multi-class testing** (`test_multi_class.py`): Per-defect-type metrics (AUROC, F1, AP)

4. **Dataset Handling** (`dataset.py`)
   - Supports MVTec-3D, Eyecandies, Real3D-AD datasets
   - Multi-view rendering with correspondence tracking
   - Class names defined in `generate_class_info()` function
   - Returns `defect_type` field for multi-class classification

5. **Prompt Learning** (`prompt_ensemble.py`, `prompts/`)
   - `prompt_ensemble.py` - Binary prompt learning with ensemble for normal/abnormal states
   - `prompts/prompt_learner_multi_class.py` - Multi-class learnable prompts for per-defect classification
   - Configurable prompt length (`n_ctx`), depth (`depth`), and text embedding length (`t_n_ctx`)

6. **Configuration** (`configs/`)
   - `mvtec_3d_defect_types.py` - Defect type mappings for MVTec-3D dataset classes
   - `defect_taxonomy_mvtec3d.py` - Extended defect taxonomy and classification

7. **Utilities** (`utils.py`, `utils_multi_class.py`)
   - `utils.py` - Data normalization, transforms, and general utilities
   - `utils_multi_class.py` - Shared utilities for multi-class training (defect type handling, text encoding)

8. **Testing & Debugging** (`tests/`, `scripts/`)
   - `tests/test_f1_metrics.py` - Unit tests for F1 score metrics calculation
   - `scripts/analyze_dataset.py` - Dataset analysis and validation tools

### Data Flow

**Binary Mode:**
```
3D Point Cloud → Multi-view Rendering → CLIP Encoder → Binary Prompts → 2-channel map
                ↓ d2_3d_cor                                    ↓              (normal, abnormal)
         2D Rendered Images                             Anomaly Scores            ↓
                ↓                                              ↓           3D Segmentation
         2D Ground Truth                               Back-projection
```

**Multi-Class Mode:**
```
3D Point Cloud → Multi-view Rendering → CLIP Encoder → Multi-class Prompts → N-channel map
                ↓ d2_3d_cor                                    ↓              [good, crack, hole, ...]
         2D Rendered Images                             Class Probabilities            ↓
                ↓                                              ↓              3D Segmentation
         2D Ground Truth + Defect Type                  Back-projection          + Classification
```

### Binary vs Multi-Class Mode

| Aspect | Binary Mode | Multi-Class Mode |
|--------|-------------|------------------|
| Files | `train.py`, `test.py` | `train_multi_class.py`, `test_multi_class.py` |
| Output | 2 channels (normal, abnormal) | N channels (one per defect type) |
| Prompts | 1 learnable prompt (normal/abnormal) | N learnable prompts (one per defect type) |
| Loss | Binary cross entropy | Cross entropy with multiple classes |
| Metrics | AUROC, AUPRO | AUROC, AUPRO + per-defect AUROC/F1/AP |
| Use Case | Detect if anomaly exists | Detect which type of anomaly |

## Common Commands

### Binary Anomaly Detection Training

```bash
# Train on specific dataset class (example: MVTec-3D "cookie" class)
bash train.sh
```

**Key training parameters:**
- `--dataset`: Dataset type (`mvtec_pc_3d_rgb`, `eye_pc_3d_rgb`, `real_pc_3d_rgb`, or `mvtec`)
- `--train_data_path`: Path to training data
- `--train_dataset_name`: Specific class to train on
- `--features_list`: Feature layers to use (e.g., `6 12 18 24`)
- `--image_size`: Input image resolution (default: 336)
- `--point_size`: Point cloud resolution (default: 18, must match dataset preprocessing)
- `--depth`, `--n_ctx`, `--t_n_ctx`: Prompt learner hyperparameters
- `--epoch`: Training epochs (default: 15)
- `--batch_size`: Batch size (default: 4)

### Multi-Class Anomaly Detection Training

```bash
# Train multi-class classifier for specific defect types
./train_multi_class.sh

# Or directly with Python
CUDA_VISIBLE_DEVICES=0 python train_multi_class.py \
    --train_dataset_name bagel \
    --train_data_path ./data/mvtec_3d_anomaly_detection \
    --save_path ./checkpoint_multi_class \
    --epoch 15 \
    --batch_size 4 \
    --point_size 336

# Train baseline variant (no pruning)
./train_multi_class_baseline.sh

# Train multi-class segmentation model
./train_multi_seg.sh
```

**Multi-class specific parameters:**
- `--train_dataset_name`: Product class (e.g., `bagel`, `cookie`, `cable_gland`)
- Defect types are auto-loaded from `configs/mvtec_3d_defect_types.py`
- Each defect type gets its own learnable prompt embeddings

### Testing

```bash
# Zero-shot testing with pre-trained weights (binary)
bash test.sh

# Multi-class testing with per-defect metrics
./test_multi_class.sh

# Cross-dataset zero-shot evaluation
./test_cross_dataset.sh

# Test without attention pruning
./test_no_pruning.sh

# Test with random baseline
./test_random_run.sh

# Or directly with Python
CUDA_VISIBLE_DEVICES=0 python test_multi_class.py \
    --checkpoint_path ./checkpoint_multi_class/bagel/epoch_15.pth \
    --train_class bagel \
    --test_class null \
    --save_path ./results_multi_class
```

**Testing parameters:**
- `--checkpoint_path`: Path to trained model checkpoint
- `--train_class`: Class used for training (for zero-shot evaluation)
- `--test_class`: Specific class to test (`null` for all classes)
- `--save_path`: Directory for results
- `--data_path`: Path to test data

### Dataset Preparation
```bash
# Generate dataset JSON files
cd generate_dataset_json
python mvtec_3d_anomaly_mvtect_3d_ad_whole.py  # All classes
python mvtec_3d_anomaly_mvtect_3d_ad_class_specific.py  # Single class
```

### Multi-view Rendering (Optional)
```bash
# Render point clouds to 2D images for custom datasets
python multi_view/multiview_mvtec.py
```

## Dataset Structure

Datasets should follow this structure:
```
dataset_name/
└── class_name/
    └── test/
        └── anomaly_type/
            ├── 2d_3d_cor/      # Point-to-pixel correspondence
            ├── 2d_gt/          # 2D ground truth masks
            ├── 2d_rendering/   # Rendered 2D images
            ├── gt/             # 3D ground truth (PNG)
            ├── gt_pcd/         # 3D ground truth (PCD)
            ├── pcd/            # 3D point clouds (PCD)
            ├── rgb/            # RGB point clouds (PCD)
            └── xyz/            # 3D point clouds (TIFF)
```

### Dataset Metadata JSON

The dataset generation creates JSON files with the following structure:
```json
{
  "d2_img_path": "path/to/rendered/image.png",
  "cls_name": "bagel",
  "specie_name": "hole",
  "anomaly": 1,
  "defect_type": "hole",  // Used for multi-class training
  "img_mask_path": "path/to/gt/mask.png",
  "d2_render_img_path": "path/to/2d/render",
  "d2_3d_cor_path": "path/to/correspondence",
  ...
}
```

The `defect_type` field is automatically extracted from the `specie_name` or directory structure and is essential for multi-class training.

## Model Configuration

### Default Hyperparameters (from train.sh/test.sh)
- Vision Encoder: ViT-L/14@336px
- Prompt length (`n_ctx`): 12
- Text embedding depth (`depth`): 9
- Text embedding length (`t_n_ctx`): 4
- Feature layers: 24 (or `6 12 18 24` for Real3D-AD)
- Image size: 336
- Point cloud size: 18
- DPAM layer replacement: Layer 20

### Model Variants
- **Point-only**: Uses only XYZ point cloud data
- **With color**: Integrates RGB information for multimodal detection
- **DAPM**: Deep Attention Prompt Mining for better feature extraction

## Key Files Reference

### Core Training & Testing Files
| File | Purpose |
|------|---------|
| `train.py` | Binary training loop with hybrid 2D/3D loss |
| `train_multi_class.py` | Multi-class training loop for per-defect classification |
| `train_multi_class_baseline.py` | Baseline variant of multi-class training |
| `train_multi_seg.py` | Multi-class segmentation training |
| `test.py` | Zero-shot binary testing with multi-modal evaluation |
| `test_multi_class.py` | Multi-class testing with per-defect metrics |
| `test_only_point.py` | Testing with point cloud only |
| `test_cross_dataset.sh` | Cross-dataset evaluation script |

### Dataset & Model Files
| File | Purpose |
|------|---------|
| `dataset.py` | Dataset loader and preprocessing (returns `defect_type` field) |
| `metrics.py` | AUROC, AUPRO, PRO score, and F1 metrics |
| `loss.py` | Focal Loss, Dice Loss, smoothness, sparsity |
| `prompt_ensemble.py` | Binary prompt learning and ensemble |
| `prompts/prompt_learner_multi_class.py` | Multi-class learnable prompt learner |
| `utils.py` | Data normalization and transforms |
| `utils_multi_class.py` | Multi-class training utilities (defect types, text encoding) |
| `visualization.py` | Anomaly visualization utilities |
| `AnomalyCLIP_lib/AnomalyCLIP.py` | Core model implementation |

### Configuration Files
| File | Purpose |
|------|---------|
| `configs/mvtec_3d_defect_types.py` | Defect type mappings for MVTec-3D |
| `configs/defect_taxonomy_mvtec3d.py` | Extended defect taxonomy |

### Testing & Debugging
| File | Purpose |
|------|---------|
| `tests/test_f1_metrics.py` | Unit tests for F1 metrics calculation |
| `scripts/analyze_dataset.py` | Dataset analysis and validation |
| `debug_labels.py` | Debugging tool for label verification |

### Demo Scripts
| File | Purpose |
|------|---------|
| `fastv_demo.py` | FastV pruning demonstration |
| `hiprune_demo.py` | HiPrune attention pruning demonstration |

## Dependencies

Install requirements from `requirements.txt`:
```bash
pip install -r requirements.txt
```

Key dependencies:
- PyTorch 2.0.0
- torchvision 0.15.1
- scikit-learn, scikit-image (metrics)
- timm (vision models)
- tqdm (progress bars)

## Important Notes

1. **Symbolic Links**: The repository uses symbolic links for `data` and `cache` directories pointing to external storage locations. Ensure these are properly set up or update paths.

2. **GPU Selection**: Scripts use `CUDA_VISIBLE_DEVICES` environment variable. Modify the `device` variable in shell scripts to change GPU.

3. **Point Cloud Resolution**: The `point_size` parameter must match the preprocessing resolution used during dataset generation. For MVTec-3D, this is typically 336 (matching image size). Using a smaller value (e.g., 18) for training can reduce GPU memory but requires proper indexing in the dataset.

4. **Evaluation Metrics**: The primary metrics are:
   - **Binary mode**: Image-level AUROC/AP, Pixel-level AUROC/AUPRO (PRO@30%FPR)
   - **Multi-class mode**: Binary AUROC/AP + Per-defect-type AUROC, F1, AP

5. **Zero-shot Settings**:
   - One-vs-Rest: Train on one class, test on remaining classes in same dataset
   - Cross-Dataset: Train on one dataset, test on completely different dataset

6. **Multi-view Rendering**: Default is 9 views for MVTec-3D. This can be changed in dataset generation scripts.

7. **Results Storage**: Results are saved to directories with naming pattern like `results/mvtec_9_12_4_mv9_mvtec_3d_pc_336_4_all/` or `results_multi_class/` for multi-class experiments.

8. **Defect Type Mappings**: For multi-class training, defect types are defined in `configs/mvtec_3d_defect_types.py`. The "combined" defect type is intentionally excluded from MVTec-3D multi-class training per implementation design.

## Development Workflow

### Binary Anomaly Detection

1. **Prepare data**: Download dataset and generate JSON files
   ```bash
   cd generate_dataset_json
   python mvtec_3d_anomaly_mvtect_3d_ad_whole.py  # All classes
   ```
2. **Train model**: Run `train.sh` or modify for specific classes
3. **Test model**: Run `test.sh` with checkpoint path
4. **Visualize results**: Check output in `--save_path` directory
5. **Evaluate metrics**: Metrics are automatically computed and logged

### Multi-Class Anomaly Detection

1. **Prepare data**: Regenerate dataset JSON with `defect_type` field
   ```bash
   cd generate_dataset_json
   python mvtec_3d_anomaly_mvtect_3d_ad_whole.py  # Includes defect_type
   ```
2. **Verify defect types**: Check configuration
   ```bash
   python configs/mvtec_3d_defect_types.py
   ```
3. **Train model**: Run `./train_multi_class.sh` or use Python directly
4. **Test model**: Run `./test_multi_class.sh` with checkpoint path
5. **Evaluate metrics**: Check both binary and per-defect-type metrics
6. **Visualize results**: Review class prediction maps and anomaly scores

### Experiment Comparison

1. **Run ablation studies**: Use pruning_ablation_run.sh to test with/without pruning
2. **Compare results**: Use compare_train_multi_class.sh to compare different approaches
3. **Run tests**: Execute tests in tests/ directory to verify metrics calculation
4. **Analyze dataset**: Use scripts/analyze_dataset.py for dataset validation

## Third-party Code

- `third_party/FastV/` - FastV implementation (referenced but not core to PointAD)
- Base CLIP implementation from OpenCLIP
- AnomalyCLIP inspiration from original AnomalyCLIP repository

## Directory Structure

```
PointAD/
├── AnomalyCLIP_lib/          # Modified CLIP implementation
│   ├── pruning/              # Attention pruning utilities
│   └── ...
├── configs/                  # Configuration files
│   ├── mvtec_3d_defect_types.py
│   └── defect_taxonomy_mvtec3d.py
├── docs/                     # Documentation
│   ├── plans/               # Implementation plans
│   ├── MULTI_CLASS_GUIDE.md
│   └── LOSS_VALUE_ANALYSIS.md
├── prompts/                  # Prompt learning modules
│   └── prompt_learner_multi_class.py
├── scripts/                  # Utility scripts
│   └── analyze_dataset.py
├── tests/                    # Unit tests
│   └── test_f1_metrics.py
├── train*.py                 # Training scripts (binary, multi-class, baseline)
├── test*.py                  # Testing scripts
├── dataset.py                # Dataset loader
├── loss.py                   # Loss functions
├── metrics.py                # Evaluation metrics
├── utils*.py                 # Utility functions
└── visualization.py          # Visualization utilities
```

## Experimental Scripts

The repository includes several experimental and comparison scripts:

- `pilot_run.sh` - Pilot experimental runs
- `pruning_ablation_run.sh` - Ablation study on attention pruning
- `run_hiprune_only.sh` - Run only HiPrune pruning
- `compare_train_multi_class.sh` - Compare different multi-class training approaches
- `test_pruning_consistency.py` - Test pruning consistency across runs
- `test_f1_example.py` - Example F1 metric calculation

## Results Directories

Experiment results are stored in separate directories:
- `results/` - General binary detection results
- `results_multi_class/` - Multi-class detection results
- `results_pilot*/` - Pilot experiment results
- `checkpoint_multi_class/` - Multi-class model checkpoints
- `checkpoint_multi_class_baseline/` - Baseline model checkpoints

## MVTec-3D Defect Types Reference

For multi-class anomaly detection, each product class has specific defect types defined in `configs/mvtec_3d_defect_types.py`:

| Product Class | Defect Types | Num Classes |
|---------------|--------------|-------------|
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

**All unique defect types** (9 total): good, contamination, crack, hole, bent, cut, thread, color, open

## Multi-Class vs Binary Detection Architecture

### Prompt Learning Differences

**Binary Mode (`prompt_ensemble.py`):**
- Uses dual context vectors: `ctx_pos` (12 tokens) for normal, `ctx_neg` (4 tokens) for abnormal
- Template-based prompts with hand-crafted descriptions
- Fixed prompt ensemble (60 templates × 2 states = 120 prompts)
- Single similarity computation between image and 2 text features

**Multi-Class Mode (`prompts/prompt_learner_multi_class.py`):**
- Unified context matrix: (N_classes, n_ctx, ctx_dim) - e.g., (4, 12, 512) for bagel
- One learnable context per defect type
- Per-class similarity computation loops through all defect types
- Hybrid loss: Multi-class Focal Loss + binary Dice Loss (aggregating all abnormal classes)

### Training Behavior

**Loss Characteristics:**
- `d2_image_loss` (2D view-level) and `d3_global_loss` (3D sample-level) have similar magnitudes
- Both use identical text features from prompt learner
- d3 averages probabilities across multiple views before computing cross entropy
- Cross entropy normalization makes losses comparable regardless of sample count

**Typical Training Progression:**
- Initial: ~0.693 (random guessing for binary classification)
- Mid-training: d2~0.23, d3~0.21 (d3 typically slightly lower due to multi-view aggregation)
- Late-training: d2~0.04, d3~0.03 (both converge together)

## Documentation

Additional documentation is available in the `docs/` directory:

### User Guides
- `docs/MULTI_CLASS_GUIDE.md` - User guide for multi-class anomaly detection
- `docs/F1_Metrics_Usage_Guide.md` - Guide for F1 score metrics calculation

### Implementation Details
- `docs/MULTI_CLASS_IMPLEMENTATION_SUMMARY.md` - Detailed multi-class implementation summary
- `docs/LOSS_VALUE_ANALYSIS.md` - Analysis of loss value behavior in multi-class training

### Project Planning
- `docs/plans/2026-03-02-multi-class-anomaly-detection.md` - Multi-class implementation plan
- `docs/plans/2026-03-03-multiads-loss-validation.md` - MultiADS loss validation plan

### Analysis Reports (Root Directory)
- `POINT_VS_MULTICLASS_PROMPT_DESIGN_COMPARISON.md` - Comparison of binary vs multi-class prompt designs
- `MultiADS_Multi_Class_Analysis_Report.md` - MultiADS architecture analysis
- `Prompt_Design_Analysis_Report.md` - Prompt learning design analysis
- `F1_Metrics_Summary.md` - F1 metrics calculation summary
- `IMPLEMENTATION_CHECKLIST.md` - Implementation checklist for multi-class features
- `QUICKSTART.md` - Quick start guide

### Component Documentation
- `prompts/CLAUDE.md` - Prompt learner module documentation
- `configs/CLAUDE.md` - Configuration module documentation
- `generate_dataset_json/CLAUDE.md` - Dataset generation documentation

## Project Status & Git Configuration

### Repository Information
- **Remote Repository**: `https://github.com/Accchenn/PointAD.git`
- **Current Branch**: `master`
- **Research Paper**: PointAD (NeurIPS 2024)

### Development Status

The codebase has been extended with the following features:
1. **Multi-class anomaly detection** - Per-defect-type classification and segmentation
2. **Enhanced prompt learning** - Multi-class learnable prompts with unified context architecture
3. **Comprehensive testing** - Per-defect metrics (AUROC, F1, AP) for detailed evaluation
4. **Ablation studies** - Pruning ablation, baseline comparisons, consistency tests
5. **Documentation** - Extensive documentation including implementation guides and analysis reports

### Uncommitted Changes

The repository has uncommitted changes including:
- Modified core files (`train.py`, `test.py`, `dataset.py`, etc.)
- New multi-class training/testing infrastructure
- Enhanced prompt learning modules
- Additional documentation and analysis reports

### Contribution Guidelines

When contributing to this repository:
1. **Multi-class features**: Use `train_multi_class.py` and `test_multi_class.py` for per-defect classification
2. **Binary features**: Use `train.py` and `test.py` for standard anomaly detection
3. **Testing**: Add unit tests to `tests/` directory
4. **Documentation**: Update relevant docs and CLAUDE.md files
5. **Shell scripts**: Add new experimental scripts with descriptive names
6. **Results**: Store experimental results in appropriate `results*/` directories

### Contact & References

For questions or issues related to:
- **PointAD framework**: Refer to the original NeurIPS 2024 paper
- **Multi-class implementation**: See `docs/MULTI_CLASS_IMPLEMENTATION_SUMMARY.md`
- **Loss behavior**: See `docs/LOSS_VALUE_ANALYSIS.md`
- **Usage**: See `QUICKSTART.md` and `docs/MULTI_CLASS_GUIDE.md`
