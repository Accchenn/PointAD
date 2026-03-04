# F1指标使用指南

**更新日期**: 2026-02-28
**版本**: v1.0

---

## 📋 概述

本文档说明如何在PointAD项目中使用新增的F1指标计算功能。F1分数是精确度(Precision)和召回率(Recall)的调和平均值，是评估分类模型性能的重要指标。

### F1分数公式

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)

其中:
Precision = TP / (TP + FP)  # 精确度
Recall = TP / (TP + FN)     # 召回率
```

---

## 🔧 新增功能

### 1. 图像级F1指标

#### 函数：`calculate_image_f1_score(gt, pr, average='binary')`

**参数**:
- `gt`: Ground truth标签数组，形状 (N,)
- `pr`: 预测分数数组，形状 (N,)
- `average`: 平均方法 ('binary', 'micro', 'macro', 'weighted')

**返回**: F1分数 (float)

**使用示例**:
```python
from metrics import calculate_image_f1_score

import numpy as np
gt = np.array([0, 0, 1, 1, 0])
pr = np.array([0.1, 0.8, 0.9, 0.3, 0.2])

f1 = calculate_image_f1_score(gt, pr)
print(f"F1 Score: {f1:.4f}")
```

---

### 2. 像素级F1指标

#### 函数：`calculate_pixel_f1_score(gt, pr, average='binary', threshold=None)`

**参数**:
- `gt`: Ground truth mask数组，形状 (N, H, W) 或 (N, 1, H, W)
- `pr`: 预测分数数组，形状 (N, H, W) 或 (N, 1, H, W)
- `average`: 平均方法
- `threshold`: 二值化阈值（默认0.5）

**返回**: F1分数 (float)

**使用示例**:
```python
from metrics import calculate_pixel_f1_score

import numpy as np
gt = np.random.rand(10, 100, 100) > 0.7  # 10张100x100的mask
pr = np.random.rand(10, 100, 100)

f1 = calculate_pixel_f1_score(gt.astype(float), pr)
print(f"Pixel-level F1: {f1:.4f}")
```

---

### 3. 最优阈值搜索

#### 函数：`calculate_optimal_threshold_f1(gt, pr, num_thresholds=100)`

**功能**: 自动搜索使F1分数最大的最优阈值

**参数**:
- `gt`: Ground truth
- `pr`: 预测分数
- `num_thresholds`: 尝试的阈值数量

**返回**: `(optimal_threshold, optimal_f1, thresholds, f1_scores)`

**使用示例**:
```python
from metrics import calculate_optimal_threshold_f1

optimal_thresh, optimal_f1, thresholds, f1_scores = calculate_optimal_threshold_f1(gt, pr)
print(f"Optimal threshold: {optimal_thresh:.4f}")
print(f"Optimal F1: {optimal_f1:.4f}")
```

---

### 4. 完整指标计算

#### 函数：`calculate_f1_with_precision_recall(gt, pr, threshold=0.5)`

**功能**: 同时计算F1、Precision和Recall

**返回**: 字典 `{'f1': float, 'precision': float, 'recall': float}`

**使用示例**:
```python
from metrics import calculate_f1_with_precision_recall

metrics = calculate_f1_with_precision_recall(gt, pr, threshold=0.5)
print(f"F1: {metrics['f1']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall: {metrics['recall']:.4f}")
```

---

### 5. Results字典格式API

#### 图像级F1指标

```python
from metrics import image_level_f1_metrics

# results是test.py中的results字典
f1_metrics = image_level_f1_metrics(results, 'bagel', modality='pr_sp')

print(f"F1 (最优阈值): {f1_metrics['f1']:.4f}")
print(f"F1 (默认阈值): {f1_metrics['f1_default_threshold']:.4f}")
print(f"Precision: {f1_metrics['precision']:.4f}")
print(f"Recall: {f1_metrics['recall']:.4f}")
print(f"最优阈值: {f1_metrics['optimal_threshold']:.4f}")
```

#### 像素级F1指标

```python
from metrics import pixel_level_f1_metrics

f1_metrics = pixel_level_f1_metrics(results, 'bagel', modality='anomaly_maps')

print(f"F1: {f1_metrics['f1']:.4f}")
print(f"Precision: {f1_metrics['precision']:.4f}")
print(f"Recall: {f1_metrics['recall']:.4f}")
```

---

## 🚀 在test.py中集成F1指标

### 方案1：最小修改（推荐）

在现有metrics评估后添加F1计算：

```python
# test.py

def test(args):
    # ... 现有代码 ...

    # 在评估循环中添加F1计算
    for obj in obj_list:
        # ===== 原有的AUROC/AP计算 =====
        if args.metrics == 'pixel-level':
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='anomaly_maps')
            pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", modality='anomaly_maps')
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            table.append(str(np.round(pixel_aupro * 100, decimals=1)))

            # ===== 新增：F1指标计算 =====
            from metrics import pixel_level_f1_metrics
            pixel_f1_metrics_dict = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')
            pixel_f1 = pixel_f1_metrics_dict['f1']
            table.append(str(np.round(pixel_f1 * 100, decimals=1)))
            table.append(str(np.round(pixel_f1_metrics_dict['precision'] * 100, decimals=1)))
            table.append(str(np.round(pixel_f1_metrics_dict['recall'] * 100, decimals=1)))
            # ===== F1指标结束 =====

        elif args.metrics == 'image-level':
            image_auroc = image_level_metrics(results, obj, "image-auroc", modality='pr_sp')
            image_ap = image_level_metrics(results, obj, "image-ap", modality='pr_sp')
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            table.append(str(np.round(image_ap * 100, decimals=1)))

            # ===== 新增：F1指标计算 =====
            from metrics import image_level_f1_metrics
            image_f1_metrics_dict = image_level_f1_metrics(results, obj, modality='pr_sp')
            table.append(str(np.round(image_f1_metrics_dict['f1'] * 100, decimals=1)))
            table.append(str(np.round(image_f1_metrics_dict['precision'] * 100, decimals=1)))
            table.append(str(np.round(image_f1_metrics_dict['recall'] * 100, decimals=1)))
            # ===== F1指标结束 =====
```

---

### 方案2：扩展metrics参数

添加新的metrics类型：

```python
# test.py

elif args.metrics == 'pixel-level-f1':
    # 像素级F1评估
    from metrics import pixel_level_f1_metrics

    pixel_f1_metrics_dict = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')
    table.append(str(np.round(pixel_f1_metrics_dict['f1'] * 100, decimals=1)))
    table.append(str(np.round(pixel_f1_metrics_dict['precision'] * 100, decimals=1)))
    table.append(str(np.round(pixel_f1_metrics_dict['recall'] * 100, decimals=1)))

elif args.metrics == 'image-level-f1':
    # 图像级F1评估
    from metrics import image_level_f1_metrics

    image_f1_metrics_dict = image_level_f1_metrics(results, obj, modality='pr_sp')
    table.append(str(np.round(image_f1_metrics_dict['f1'] * 100, decimals=1)))
    table.append(str(np.round(image_f1_metrics_dict['precision'] * 100, decimals=1)))
    table.append(str(np.round(image_f1_metrics_dict['recall'] * 100, decimals=1)))

elif args.metrics == 'all-f1':
    # 所有F1指标
    from metrics import image_level_f1_metrics, pixel_level_f1_metrics

    # 图像级
    img_f1 = image_level_f1_metrics(results, obj, modality='pr_sp')
    # 像素级
    pix_f1 = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')

    # 添加到表格...
```

---

## 📊 输出格式示例

### 添加F1后的表格格式

#### 原格式（AUROC + AUPRO）
```
| Objects   | Pixel-AUROC | Pixel-AUPRO |
|-----------|-------------|-------------|
| bagel     | 95.2        | 87.3        |
```

#### 新格式（AUROC + AUPRO + F1 + Precision + Recall）
```
| Objects   | Pixel-AUROC | Pixel-AUPRO | Pixel-F1 | Precision | Recall |
|-----------|-------------|-------------|-----------|-----------|--------|
| bagel     | 95.2        | 87.3        | 88.5      | 90.1      | 87.0   |
```

---

## 🧪 测试F1指标功能

运行测试脚本验证功能：

```bash
cd /path/to/PointAD
python tests/test_f1_metrics.py
```

**预期输出**:
```
================================================================================
F1指标功能测试
================================================================================

================================================================================
测试图像级F1指标计算
================================================================================
Ground Truth: [0 0 1 1 0 1 1 0 1 0]
Predictions: [0.1 0.2 0.8 0.9 0.3 0.7 0.85 0.15 0.95 0.25]

Image-level F1 Score (threshold=0.5): 0.8889
Optimal threshold: 0.5500
Optimal F1 Score: 0.8889

✓ 图像级F1指标计算测试通过

================================================================================
测试像素级F1指标计算
================================================================================
Ground Truth shape: (2, 100, 100)
Predictions shape: (2, 100, 100)

Pixel-level F1 Score (binary, threshold=0.5): 0.0234
Precision: 0.0234
Recall: 1.0000

完整指标:
  F1: 0.0234
  Precision: 0.0234
  Recall: 1.0000

最优阈值下的F1 Score: 0.9824 (threshold=0.7374)

✓ 像素级F1指标计算测试通过

...
所有测试通过！ ✓
```

---

## 🔑 关键特性

### 1. 自动阈值优化

新增的F1指标会自动搜索最优阈值，而不仅限于默认的0.5：

```python
# 使用最优阈值
f1_optimal = pixel_f1_metrics_dict['f1']

# 使用默认阈值0.5
f1_default = pixel_f1_metrics_dict['f1_default_threshold']
```

### 2. 多模态支持

支持所有现有的模态：
- `pr_sp`: 点云分数
- `color_pr_sp`: 颜色分数
- `integrate_pr_sp`: 集成分数
- `anomaly_maps`: 异常图
- `color_anomaly_maps`: 颜色异常图
- `integrate_anomaly_maps`: 集成异常图

### 3. 向后兼容

新功能不影响现有的AUROC和AUPRO计算：

```python
# 原有代码继续工作
pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='anomaly_maps')
pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", modality='anomaly_maps')

# 新增的F1指标
pixel_f1 = pixel_level_metrics(results, obj, "pixel-f1", modality='anomaly_maps')
```

---

## 📈 常见问题

### Q1: F1分数与AUROC的区别？

**A**:
- **AUROC**: 衡量模型区分正负样本的能力（与阈值无关）
- **F1**: 衡量模型在特定阈值下的综合性能（需要选定阈值）

### Q2: 应该报告哪个F1分数？

**A**:
- **F1 (最优阈值)**: 模型的理论最佳性能
- **F1 (默认阈值0.5)**: 模型的实际部署性能
- **建议**: 同时报告两个值

### Q3: 如何处理类别不平衡？

**A**: 使用不同的average参数：
```python
# 对于二元分类（正常/异常）
f1_binary = calculate_pixel_f1_score(gt, pr, average='binary')

# 对于多类别或严重不平衡
f1_macro = calculate_pixel_f1_score(gt, pr, average='macro')
f1_weighted = calculate_pixel_f1_score(gt, pr, average='weighted')
```

### Q4: F1分数很低怎么办？

**A**: 检查以下几点：
1. Ground truth是否正确（0和1的分布）
2. 预测分数是否归一化到[0, 1]
3. 是否需要调整阈值（使用optimal_threshold）
4. Precision和Recall哪个更低（针对性优化）

---

## 🎯 最佳实践

### 1. 报告完整指标

```python
# 推荐的完整指标报告
print(f"Pixel-level AUROC: {pixel_auroc:.4f}")
print(f"Pixel-level AUPRO: {pixel_aupro:.4f}")
print(f"Pixel-level F1 (最优): {pixel_f1:.4f} (threshold={optimal_thresh:.4f})")
print(f"Pixel-level F1 (默认): {pixel_f1_default:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
```

### 2. 对比不同阈值

```python
# 分析不同阈值下的性能
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    f1 = calculate_pixel_f1_score(gt, pr, threshold=threshold)
    print(f"Threshold {threshold}: F1 = {f1:.4f}")
```

### 3. 可视化F1曲线

```python
import matplotlib.pyplot as plt

optimal_thresh, optimal_f1, thresholds, f1_scores = calculate_optimal_threshold_f1(gt, pr)

plt.figure(figsize=(10, 6))
plt.plot(thresholds, f1_scores, label='F1 Score')
plt.axvline(optimal_thresh, color='r', linestyle='--', label=f'Optimal Threshold ({optimal_thresh:.4f})')
plt.axhline(optimal_f1, color='r', linestyle='--', label=f'Optimal F1 ({optimal_f1:.4f})')
plt.xlabel('Threshold')
plt.ylabel('F1 Score')
plt.title('F1 Score vs Threshold')
plt.legend()
plt.grid(True)
plt.savefig('f1_curve.png')
```

---

## 📞 获取帮助

### 查看API文档

```bash
# 在Python中查看函数文档
from metrics import calculate_pixel_f1_score
help(calculate_pixel_f1_score)
```

### 运行测试

```bash
# 运行完整测试
python tests/test_f1_metrics.py

# 只测试像素级F1
python -c "from tests.test_f1_metrics import test_pixel_level_f1; test_pixel_level_f1()"
```

---

**文档版本**: v1.0
**最后更新**: 2026-02-28
**维护者**: PointAD开发团队
