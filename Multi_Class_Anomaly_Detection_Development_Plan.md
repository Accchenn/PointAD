# PointAD 多类型异常检测开发计划

**项目目标**: 在PointAD框架中实现多类型（多类别）3D异常检测与分割
**参考方案**: MultiADS (ICCV 2025)
**开发周期**: 预计4-6周
**开始日期**: 2025-02-27

---

## 一、项目概述

### 1.1 当前状态
- **PointAD**: 支持3D点云的二元异常检测（正常 vs 异常）
- **输出**: 单一异常分数图 + 二元分割mask

### 1.2 目标状态
- **PointAD-Multi**: 支持3D点云的多类型异常检测（正常 vs 缺陷A vs 缺陷B vs ...）
- **输出**: 多类别异常分数图 + 多类别分割mask

### 1.3 技术路线
借鉴MultiADS的多类别框架，结合PointAD的2D/3D融合架构：
```
3D点云 → 多视图渲染 → CLIP编码 → 多类别文本提示 → 多类别相似度
  ↓           ↓                                    ↓
点云特征   渲染特征                         [正常, 缺陷A, 缺陷B, ...]
  ↓           ↓                                    ↓
  融合 ←──────────────→ 多类别概率图 → 多类别分割mask
```

---

## 二、开发阶段划分

### 阶段一：数据准备与标注（1-2周）

#### 任务1.1: 分析现有数据集的缺陷类型
**优先级**: 高
**负责人**: _
**预计时间**: 2-3天

**子任务**:
- [ ] 分析MVTec-3D数据集的缺陷类型分布
  ```python
  # 示例：bagel产品的缺陷类型
  bagel_defects = {
      'good': 0,          # 正常
      'broken': 1,        # 破碎
      'combined': 2,      # 组合缺陷
      'cut': 3,           # 切割
      'discolor': 4,      # 变色
      'fold': 5,          # 折叠
      'glued': 6,         # 粘连
      'rough': 7          # 粗糙
  }
  ```

- [ ] 分析Eyecandies数据集的缺陷类型
- [ ] 分析Real3D-AD数据集的缺陷类型

**交付物**:
- `docs/defect_taxonomy.md` - 缺陷类型分类体系文档
- 每个产品类别的缺陷类型清单

---

#### 任务1.2: 扩展数据集格式
**优先级**: 高
**预计时间**: 3-5天

**目标**: 修改数据集加载器以支持多类别标签

**需要修改的文件**:
- `dataset.py` - Dataset类
- `generate_dataset_json/*.py` - 数据集生成脚本

**实现细节**:
```python
# 修改数据集返回格式
def __getitem__(self, index):
    return {
        'img': img,                    # 2D渲染图像
        'd2_render_img': ...,          # 多视图渲染
        'd2_3d_cor': ...,              # 2D-3D对应关系
        'img_mask': img_mask,          # 3D分割mask (修改为多类别)
        'cls_name': cls_name,          # 产品类别
        'anomaly': anomaly,            # 0=正常, 1=异常 (保留兼容性)
        'defect_type': defect_type,    # 新增：缺陷类型ID
        'defect_name': defect_name,    # 新增：缺陷类型名称
    }
```

**数据集JSON格式修改**:
```json
{
    "img_path": "...",
    "mask_path": "...",
    "cls_name": "bagel",
    "anomaly": 1,
    "defect_type": 3,        // 新增：缺陷类型ID
    "defect_name": "cut",    // 新增：缺陷类型名称
    "specie_name": "cut"
}
```

**交付物**:
- 修改后的`dataset.py`
- 修改后的数据集生成脚本
- 更新后的数据集JSON文件

---

### 阶段二：提示工程与模型改造（1-2周）

#### 任务2.1: 设计多类别文本提示
**优先级**: 高
**预计时间**: 3-5天

**目标**: 为每种缺陷类型设计文本描述

**需要创建的文件**:
- `prompts/multi_class_prompts.py`

**实现框架**:
```python
# prompts/multi_class_prompts.py

def get_defect_prompts_mvtec3d():
    """为MVTec-3D数据集定义多类别提示"""

    # 正常类别提示
    normal_prompts = [
        '{}',
        'flawless {}',
        'perfect {}',
        'unblemished {}',
        '{} without defect',
        '{} without damage',
        '{} in pristine condition'
    ]

    # 针对不同产品类别的缺陷提示
    product_defect_prompts = {
        'bagel': {
            'broken': ['broken {}', '{} with breakage defect', 'cracked {}'],
            'combined': ['{} with combined defects', 'multi-defective {}'],
            'cut': ['cut {}', '{} with cut defect', 'sliced {}'],
            'discolor': ['discolored {}', '{} with color change', 'stained {}'],
            'fold': ['folded {}', '{} with fold defect'],
            'glued': ['glued {}', '{} with adhesive residue'],
            'rough': ['rough {}', '{} with rough surface', 'abrasive {}']
        },
        'cable_gland': {
            'bent': ['bent {}', '{} bent out of shape', 'deformed {}'],
            'cut': ['cut {}', '{} severed', 'damaged {}'],
            # ... 更多缺陷类型
        },
        # ... 更多产品类别
    }

    return normal_prompts, product_defect_prompts


def encode_multi_class_text_prompts(model, obj_list, tokenizer, device):
    """编码多类别文本提示为CLIP嵌入"""
    normal_prompts, defect_prompts = get_defect_prompts_mvtec3d()

    text_features = {}

    for obj in obj_list:
        # 1. 编码正常提示
        normal_texts = [p.format(obj) for p in normal_prompts]
        normal_features = encode_text_with_prompt_ensemble(
            model, normal_texts, tokenizer, device
        )

        # 2. 编码该产品的所有缺陷类型提示
        defect_features_list = []
        defect_types = defect_prompts[obj].keys()

        for defect_type in defect_types:
            defect_texts = [p.format(obj) for p in defect_prompts[obj][defect_type]]
            defect_features = encode_text_with_prompt_ensemble(
                model, defect_texts, tokenizer, device
            )
            defect_features_list.append(defect_features)

        # 3. 组合所有类别的文本特征
        # 形状: (num_classes, embed_dim)
        # num_classes = 1 (normal) + num_defect_types
        all_features = torch.cat([normal_features] + defect_features_list, dim=0)
        text_features[obj] = all_features

        # 保存类别名称映射
        text_features[f'{obj}_class_names'] = ['normal'] + list(defect_types)

    return text_features
```

**交付物**:
- `prompts/multi_class_prompts.py`
- `docs/prompt_design_guide.md` - 提示设计指南

---

#### 任务2.2: 修改模型架构支持多类别输出
**优先级**: 高
**预计时间**: 3-5天

**需要修改的文件**:
- `train.py` - 训练脚本
- `test.py` - 测试脚本
- `test_only_point.py` - 点云测试脚本

**关键修改点**:

1. **训练阶段** (`train.py`):
```python
def train_multi_class(args):
    # ... 初始化代码 ...

    # 1. 加载多类别文本提示
    text_features = encode_multi_class_text_prompts(
        model, obj_list, tokenizer, device
    )

    # 2. 修改输出维度
    num_classes = len(text_features[f'{obj}_class_names'])  # 例如: 8类

    # 3. 计算多类别相似度
    for items in train_dataloader:
        # ... 获取图像特征 ...

        # 图像级别多类别分类
        text_probs = ((image_features @ text_features) * 100.).softmax(dim=-1)
        # 形状: (B, num_classes)

        # 像素级别多类别分割
        for layer in range(len(patch_tokens)):
            anomaly_map = ((patch_tokens[layer] @ text_features) * 100.)
            # 形状: (B, L, num_classes)
            anomaly_map = torch.softmax(anomaly_map, dim=1)
            # 形状: (B, num_classes, H, W)

        # ... 计算损失 ...
```

2. **测试阶段** (`test.py`):
```python
def test_multi_class(args):
    # ... 初始化代码 ...

    results = {}
    results['multi_class_masks'] = []  # 新增：多类别mask
    results['defect_types'] = []       # 新增：缺陷类型

    for items in test_dataloader:
        # ... 推理 ...

        # 获取每个像素的类别预测
        pred_class = np.argmax(anomaly_map, axis=1)  # (B, H, W)
        results['multi_class_masks'].append(pred_class)

        # 获取每个缺陷类别的置信度
        for cls_idx in range(num_classes):
            class_anomaly_map = anomaly_map[:, cls_idx, :, :]
            results[f'anomaly_map_{class_names[cls_idx]}'].append(class_anomaly_map)
```

**交付物**:
- 修改后的`train.py`（向后兼容，支持多模式）
- 修改后的`test.py`
- 修改后的`test_only_point.py`

---

### 阶段三：损失函数与优化（1周）

#### 任务3.1: 实现多类别损失函数
**优先级**: 高
**预计时间**: 3-4天

**需要修改的文件**:
- `loss.py` - 损失函数

**实现方案**:
```python
# loss.py - 新增多类别损失

class MultiClassFocalLoss(nn.Module):
    """多类别Focal Loss"""
    def __init__(self, alpha=None, gamma=2, num_classes=None, balance_index=0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes
        self.balance_index = balance_index

    def forward(self, logit, target):
        """
        Args:
            logit: (B, num_classes, H, W) - 预测的logits
            target: (B, H, W) - 多类别标签 (0, 1, 2, ..., num_classes-1)
        """
        # 转换为one-hot编码
        target_one_hot = F.one_hot(target.long(), num_classes=self.num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # (B, num_classes, H, W)

        # Softmax
        prob = F.softmax(logit, dim=1)

        # Focal loss计算
        pt = (target_one_hot * prob).sum(dim=1)  # (B, H, W)
        focal_loss = -self.alpha * torch.pow((1 - pt), self.gamma) * torch.log(pt + 1e-8)

        return focal_loss.mean()


class MultiClassDiceLoss(nn.Module):
    """多类别Dice Loss"""
    def __init__(self, num_classes, smooth=1e-7, ignore_index=None):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        """
        Args:
            pred: (B, num_classes, H, W) - 预测概率
            target: (B, H, W) - 多类别标签
        """
        # 转换为one-hot
        target_one_hot = F.one_hot(target.long(), num_classes=self.num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

        # 对每个类别计算Dice
        dice_scores = []
        for cls_idx in range(self.num_classes):
            if self.ignore_index is not None and cls_idx == self.ignore_index:
                continue

            pred_cls = pred[:, cls_idx, :, :]
            target_cls = target_one_hot[:, cls_idx, :, :]

            intersection = (pred_cls * target_cls).sum()
            union = pred_cls.sum() + target_cls.sum()

            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)

        # 平均Dice
        dice_loss = 1 - torch.stack(dice_scores).mean()

        return dice_loss


class CombinedMultiClassLoss(nn.Module):
    """组合损失：Focal Loss + Dice Loss"""
    def __init__(self, num_classes, focal_weight=0.5, dice_weight=0.5, alpha=0.25, gamma=2):
        super().__init__()
        self.focal_loss = MultiClassFocalLoss(
            alpha=alpha, gamma=gamma, num_classes=num_classes
        )
        self.dice_loss = MultiClassDiceLoss(num_classes=num_classes)
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        focal = self.focal_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return self.focal_weight * focal + self.dice_weight * dice
```

**训练集成**:
```python
# train.py - 修改损失函数调用

def train_multi_class(args):
    # ... 初始化 ...

    # 获取类别数量
    num_defect_types = len(product_defect_prompts[args.train_dataset_name])
    num_classes = num_defect_types + 1  # +1 for normal

    # 初始化多类别损失
    criterion = CombinedMultiClassLoss(
        num_classes=num_classes,
        focal_weight=0.5,
        dice_weight=0.5,
        alpha=0.25,  # 可调整类别权重
        gamma=2
    )

    # 训练循环
    for epoch in range(args.epoch):
        for items in train_dataloader:
            # ... 前向传播 ...

            # 多类别损失计算
            gt_mask_multi_class = items['gt_mask_multi_class']  # (B, H, W)
            loss = criterion(anomaly_map, gt_mask_multi_class)

            # ... 反向传播 ...
```

**交付物**:
- 扩展后的`loss.py`（包含多类别损失函数）
- 集成多类别损失的`train.py`

---

### 阶段四：评估指标实现（3-5天）

#### 任务4.1: 实现多类别评估指标
**优先级**: 高
**预计时间**: 3-5天

**需要修改的文件**:
- `metrics.py` - 评估指标

**实现方案**:
```python
# metrics.py - 新增多类别评估指标

from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import label_binarize

def pixel_level_multi_class_metrics(results, obj, num_classes):
    """
    像素级多类别评估指标

    Args:
        results: 测试结果字典
        obj: 产品类别名称
        num_classes: 类别数量（包括normal）

    Returns:
        dict: 包含各种评估指标
    """
    gt = results[obj]['multi_class_gt']  # (N, H, W)
    pr = results[obj]['multi_class_pred'] # (N, num_classes, H, W)

    # 展平
    gt_flat = gt.ravel()  # (N*H*W,)
    pr_flat = pr.transpose(0, 2, 3, 1).reshape(-1, num_classes)  # (N*H*W, num_classes)

    # One-hot编码ground truth
    gt_one_hot = label_binarize(gt_flat, classes=range(num_classes))

    metrics = {}

    # 1. Overall AUROC (macro)
    metrics['auroc_macro'] = roc_auc_score(
        gt_one_hot, pr_flat, multi_class='ovr', average='macro'
    )

    # 2. Per-class AUROC
    metrics['auroc_per_class'] = roc_auc_score(
        gt_one_hot, pr_flat, multi_class='ovr', average=None
    )

    # 3. Overall AP (macro)
    metrics['ap_macro'] = average_precision_score(
        gt_one_hot, pr_flat, average='macro'
    )

    # 4. Per-class AP
    metrics['ap_per_class'] = average_precision_score(
        gt_one_hot, pr_flat, average=None
    )

    # 5. F1-Score (基于预测类别)
    pred_classes = np.argmax(pr_flat, axis=1)
    metrics['f1_macro'] = f1_score(gt_flat, pred_classes, average='macro')
    metrics['f1_per_class'] = f1_score(gt_flat, pred_classes, average=None)

    # 6. 混淆矩阵
    metrics['confusion_matrix'] = confusion_matrix(
        gt_flat, pred_classes, labels=range(num_classes)
    )

    # 7. Mean IoU (mIoU)
    iou_per_class = []
    for cls_idx in range(num_classes):
        gt_cls = (gt_flat == cls_idx)
        pred_cls = (pred_classes == cls_idx)
        intersection = np.logical_and(gt_cls, pred_cls).sum()
        union = np.logical_or(gt_cls, pred_cls).sum()
        iou = intersection / (union + 1e-7)
        iou_per_class.append(iou)

    metrics['miou'] = np.mean(iou_per_class)
    metrics['iou_per_class'] = iou_per_class

    return metrics


def compute_defect_type_statistics(results, dataset_name):
    """
    按缺陷类型统计性能

    Args:
        results: 测试结果字典
        dataset_name: 数据集名称

    Returns:
        dict: 每种缺陷类型的平均性能
    """
    defect_stats = {}

    for obj in results.keys():
        if 'multi_class_gt' not in results[obj]:
            continue

        # 获取该产品类别的指标
        num_classes = results[obj]['num_classes']
        class_names = results[obj]['class_names']

        metrics = pixel_level_multi_class_metrics(results, obj, num_classes)

        # 按缺陷类型聚合
        for cls_idx, cls_name in enumerate(class_names):
            if cls_name not in defect_stats:
                defect_stats[cls_name] = {
                    'auroc': [],
                    'ap': [],
                    'f1': [],
                    'iou': []
                }

            defect_stats[cls_name]['auroc'].append(metrics['auroc_per_class'][cls_idx])
            defect_stats[cls_name]['ap'].append(metrics['ap_per_class'][cls_idx])
            defect_stats[cls_name]['f1'].append(metrics['f1_per_class'][cls_idx])
            defect_stats[cls_name]['iou'].append(metrics['iou_per_class'][cls_idx])

    # 计算平均值
    summary = {}
    for defect_name, stats in defect_stats.items():
        summary[defect_name] = {
            'auroc_mean': np.mean(stats['auroc']),
            'auroc_std': np.std(stats['auroc']),
            'ap_mean': np.mean(stats['ap']),
            'ap_std': np.std(stats['ap']),
            'f1_mean': np.mean(stats['f1']),
            'f1_std': np.std(stats['f1']),
            'iou_mean': np.mean(stats['iou']),
            'iou_std': np.std(stats['iou']),
            'num_samples': len(stats['auroc'])
        }

    return summary


def print_multi_class_results_table(results, dataset_name):
    """打印多类别结果表格"""
    defect_stats = compute_defect_type_statistics(results, dataset_name)

    table = []
    for defect_name in sorted(defect_stats.keys()):
        stats = defect_stats[defect_name]
        table.append([
            defect_name,
            f"{stats['auroc_mean']:.1f}±{stats['auroc_std']:.1f}",
            f"{stats['ap_mean']:.1f}±{stats['ap_std']:.1f}",
            f"{stats['f1_mean']:.1f}±{stats['f1_std']:.1f}",
            f"{stats['iou_mean']:.1f}±{stats['iou_std']:.1f}",
            f"{stats['num_samples']}"
        ])

    headers = ['Defect Type', 'AUROC', 'AP', 'F1', 'IoU', 'Samples']
    print(tabulate(table, headers=headers, tablefmt='pipe'))

    return defect_stats
```

**交付物**:
- 扩展后的`metrics.py`
- 评估结果可视化脚本

---

### 阶段五：测试与验证（1周）

#### 任务5.1: 单元测试
**优先级**: 中
**预计时间**: 2-3天

**测试内容**:
- [ ] 数据加载：验证多类别标签正确加载
- [ ] 提示编码：验证文本提示生成正确
- [ ] 模型推理：验证多类别输出维度正确
- [ ] 损失计算：验证损失函数收敛
- [ ] 评估指标：验证指标计算正确

**测试脚本**:
```python
# tests/test_multi_class.py

import unittest
import torch
import numpy as np

class TestMultiClassAnomalyDetection(unittest.TestCase):
    def test_dataset_multi_class_loading(self):
        """测试数据集多类别加载"""
        # 实现测试逻辑
        pass

    def test_prompt_encoding(self):
        """测试提示编码"""
        # 实现测试逻辑
        pass

    def test_model_output_shape(self):
        """测试模型输出形状"""
        # 实现测试逻辑
        pass

    def test_loss_computation(self):
        """测试损失计算"""
        # 实现测试逻辑
        pass

    def test_metrics_computation(self):
        """测试指标计算"""
        # 实现测试逻辑
        pass
```

---

#### 任务5.2: 端到端测试
**优先级**: 高
**预计时间**: 3-4天

**测试流程**:
1. **小规模验证**：
   ```bash
   # 在单个产品类别上测试
   python train_multi_class.py \
       --dataset mvtec_pc_3d_rgb \
       --train_data_path data/mvtec_3d_anomaly_detection \
       --train_dataset_name bagel \
       --num_classes 8 \
       --save_path ./exps/multi_class/bagel/ \
       --epoch 5
   ```

2. **完整测试**：
   ```bash
   # 在所有产品类别上测试
   bash train_multi_class.sh
   bash test_multi_class.sh
   ```

3. **性能对比**：
   - 与二元版本对比性能
   - 与MultiADS对比（在相同数据集上）

**交付物**:
- 测试报告
- 性能对比分析
- 问题修复记录

---

## 三、文件清单与修改计划

### 3.1 新增文件

```
PointAD/
├── prompts/
│   └── multi_class_prompts.py          # 多类别文本提示
├── train_multi_class.py                # 多类别训练脚本（新）
├── test_multi_class.py                 # 多类别测试脚本（新）
├── test_multi_class.sh                 # 多类别测试shell脚本（新）
├── train_multi_class.sh                # 多类别训练shell脚本（新）
├── visualization_multi_class.py        # 多类别可视化（新）
├── tests/
│   └── test_multi_class.py             # 单元测试（新）
├── docs/
│   ├── defect_taxonomy.md              # 缺陷分类体系（新）
│   ├── prompt_design_guide.md          # 提示设计指南（新）
│   └── multi_class_results.md          # 实验结果（新）
└── scripts/
    └── convert_dataset_to_multi.py     # 数据集转换脚本（新）
```

### 3.2 修改文件

```
PointAD/
├── dataset.py                          # 添加defect_type字段
├── loss.py                             # 添加多类别损失函数
├── metrics.py                          # 添加多类别评估指标
├── prompt_ensemble.py                  # 添加多类别提示支持（向后兼容）
└── CLAUDE.md                           # 更新文档
```

---

## 四、实施时间表

| 阶段 | 任务 | 预计时间 | 依赖项 | 里程碑 |
|------|------|---------|--------|--------|
| **阶段一** | 数据准备 | 1-2周 | 无 | 完成数据集分析和格式扩展 |
| 任务1.1 | 分析缺陷类型 | 2-3天 | 无 | 缺陷分类体系文档 |
| 任务1.2 | 扩展数据集格式 | 3-5天 | 1.1 | 支持多类别标签的数据集 |
| **阶段二** | 模型改造 | 1-2周 | 阶段一 | 完成提示设计和模型修改 |
| 任务2.1 | 设计文本提示 | 3-5天 | 1.2 | 多类别提示框架 |
| 任务2.2 | 修改模型架构 | 3-5天 | 2.1 | 多类别推理代码 |
| **阶段三** | 损失函数 | 1周 | 阶段二 | 完成多类别损失实现 |
| 任务3.1 | 实现损失函数 | 3-4天 | 2.2 | 多类别损失函数 |
| **阶段四** | 评估指标 | 3-5天 | 阶段三 | 完成评估指标实现 |
| 任务4.1 | 实现评估指标 | 3-5天 | 3.1 | 多类别评估工具 |
| **阶段五** | 测试验证 | 1周 | 阶段四 | 完成测试和验证 |
| 任务5.1 | 单元测试 | 2-3天 | 4.1 | 单元测试套件 |
| 任务5.2 | 端到端测试 | 3-4天 | 5.1 | 测试报告 |

**总计**: 4-6周

---

## 五、技术风险与应对方案

### 风险1: 数据集标注问题
**风险描述**: MVTec-3D等数据集可能缺少细粒度的缺陷类型标注

**应对方案**:
- 方案A: 使用现有的子目录名作为缺陷类型（如`/bagel/test/cut/`）
- 方案B: 手工标注部分数据作为验证集
- 方案C: 使用MultiADS的VisA数据集（已有多类别标注）

### 风险2: 类别不平衡
**风险描述**: 不同缺陷类型的样本数量差异较大

**应对方案**:
- 使用加权损失函数（Focal Loss的alpha参数）
- 数据增强（针对少数类别）
- 过采样/欠采样策略

### 风险3: 计算开销增大
**风险描述**: 多类别分类会增加计算量和内存占用

**应对方案**:
- 梯度累积策略
- 混合精度训练（FP16）
- 特征缓存策略

### 风险4: 性能下降
**风险描述**: 多类别分类可能降低检测性能

**应对方案**:
- 层次化分类策略（先二分，再细分）
- 类别合并策略（相似缺陷类型合并）
- 阈值调优（每类单独优化阈值）

---

## 六、向后兼容性

为确保现有代码继续工作，采用以下策略：

1. **参数化控制**：
   ```python
   # train.py
   parser.add_argument("--multi_class", action='store_true',
                      help="Enable multi-class anomaly detection")
   ```

2. **数据格式兼容**：
   - 新增字段（defect_type）使用默认值
   - 保留原有anomaly字段

3. **独立脚本**：
   - 创建`train_multi_class.py`和`test_multi_class.py`
   - 保留原有的`train.py`和`test.py`

---

## 七、成功标准

### 7.1 功能标准
- [x] 支持至少3种缺陷类型的多类别分类
- [ ] 在MVTec-3D上mIoU > 60%
- [ ] 保留二元模式下的性能（AUROC下降 < 2%）

### 7.2 性能标准
| 指标 | 目标 |
|------|------|
| 平均AUROC (per-class) | > 85% |
| 平均AP (per-class) | > 75% |
| 平均F1 (per-class) | > 70% |
| 平均IoU (per-class) | > 60% |

### 7.3 代码质量标准
- [ ] 单元测试覆盖率 > 70%
- [ ] 代码符合PEP8规范
- [ ] 所有函数有文档字符串
- [ ] CLAUDE.md更新完整

---

## 八、后续优化方向

### 短期优化（1-2个月）
1. **层次化分类**：
   ```
   正常/异常 → 缺陷大类 → 具体缺陷类型
   ```

2. **不确定性估计**：
   - 添加贝叶斯不确定性
   - 置信度校准

3. **主动学习**：
   - 不确定性采样
   - 人类标注闭环

### 中期优化（3-6个月）
1. **跨数据集泛化**：
   - 域适应技术
   - 元学习

2. **增量学习**：
   - 持续学习新缺陷类型
   - 灾难性遗忘缓解

3. **多模态融合**：
   - 深度信息
   - 纹理特征
   - 时序信息（视频）

### 长期研究方向（6-12个月）
1. **自监督预训练**：
   - 对比学习
   - 掩码建模

2. **可解释性增强**：
   - 注意力可视化
   - 决策路径分析

3. **边缘部署**：
   - 模型压缩
   - 实时推理优化

---

## 九、参考文献

1. **MultiADS**:
   - Sadikaj et al. "MultiADS: Defect-aware Supervision for Multi-type Anomaly Detection and Segmentation in Zero-Shot Learning." ICCV 2025.

2. **PointAD**:
   - Zhou et al. "PointAD: Comprehending 3D Anomalies from Points and Pixels for Zero-shot 3D Anomaly Detection." NeurIPS 2024.

3. **相关技术**:
   - CLIP (Radford et al., 2021)
   - Focal Loss (Lin et al., 2017)
   - Dice Loss (Sudre et al., 2017)

---

## 十、资源需求

### 10.1 人力资源
- **算法工程师** 1名（全职）
- **数据标注员** 1名（兼职，2周）

### 10.2 计算资源
- **GPU**: 至少1张 A100 (40GB) 或等价资源
- **存储**: 至少500GB SSD（用于数据集和模型）
- **内存**: 64GB+ RAM

### 10.3 数据需求
- MVTec-3D 数据集
- Eyecandies 数据集
- Real3D-AD 数据集
- (可选) VisA扩展数据集（用于对比）

---

**文档版本**: v1.0
**最后更新**: 2025-02-27
**维护者**: PointAD开发团队
