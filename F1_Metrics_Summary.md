# F1指标功能总结

**更新日期**: 2026-02-28
**状态**: ✅ 已完成并测试

---

## 📦 已完成的改动

### 1. 扩展 `metrics.py`

✅ **新增函数**:

| 函数名 | 功能 | 返回值 |
|--------|------|--------|
| `calculate_image_f1_score()` | 图像级F1计算 | float |
| `calculate_pixel_f1_score()` | 像素级F1计算 | float |
| `calculate_optimal_threshold_f1()` | 最优阈值搜索 | (threshold, f1, thresholds, f1_scores) |
| `calculate_pixel_precision_recall()` | Precision/Recall计算 | (precision, recall) |
| `calculate_f1_with_precision_recall()` | 完整指标计算 | dict {f1, precision, recall} |
| `image_level_f1_metrics()` | 图像级F1指标（results格式） | dict |
| `pixel_level_f1_metrics()` | 像素级F1指标（results格式） | dict |

✅ **扩展现有函数**:
- `image_level_metrics()` - 支持 `'image-f1'` metric
- `pixel_level_metrics()` - 支持 `'pixel-f1'` metric

### 2. 创建测试文件

✅ `tests/test_f1_metrics.py` - F1指标功能测试脚本

✅ `test_f1_example.py` - test.py集成示例代码

✅ `docs/F1_Metrics_Usage_Guide.md` - 完整使用指南

---

## 🎯 核心功能

### 1. 图像级F1指标

```python
from metrics import image_level_f1_metrics

# 计算图像级F1
f1_dict = image_level_f1_metrics(results, 'bagel', modality='pr_sp')

# 输出:
# {
#     'f1': 0.85,              # 最优阈值下的F1
#     'f1_default_threshold': 0.78,  # 阈值0.5下的F1
#     'precision': 0.87,
#     'recall': 0.83,
#     'optimal_threshold': 0.62    # 最优阈值
# }
```

### 2. 像素级F1指标

```python
from metrics import pixel_level_f1_metrics

# 计算像素级F1
f1_dict = pixel_level_f1_metrics(results, 'bagel', modality='anomaly_maps')

# 输出格式同上
```

### 3. 自动阈值优化

所有F1计算都会自动搜索最优阈值，而不仅限于0.5：

```python
# 最优阈值下的F1（模型的最佳性能）
f1_optimal = f1_dict['f1']

# 默认阈值0.5下的F1（实际部署性能）
f1_default = f1_dict['f1_default_threshold']
```

---

## 🚀 快速开始

### 测试F1功能

```bash
# 运行测试脚本
python tests/test_f1_metrics.py
```

### 在test.py中使用（最小修改）

```python
# 在test.py的评估循环中添加：
from metrics import pixel_level_f1_metrics

# 像素级评估时
if args.metrics == 'pixel-level':
    # 原有代码
    pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='anomaly_maps')
    table.append(str(np.round(pixel_auroc * 100, decimals=1)))

    # 添加F1
    f1_dict = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')
    table.append(str(np.round(f1_dict['f1'] * 100, decimals=1)))
```

### 输出示例

```
| Objects | Pixel-AUROC | Pixel-AUPRO | Pixel-F1 | Precision | Recall |
|---------|-------------|-------------|----------|-----------|--------|
| bagel   | 95.2        | 87.3        | 88.5     | 90.1      | 87.0   |
```

---

## 📊 支持的模态

F1指标支持所有现有的数据模态：

| 模态 | 说明 | modality参数 |
|------|------|--------------|
| 点云 | 仅使用点云 | `'anomaly_maps'` |
| 颜色 | 仅使用颜色信息 | `'color_anomaly_maps'` |
| 集成 | 点云+颜色融合 | `'integrate_anomaly_maps'` |
| 图像级点云 | 图像级点云分数 | `'pr_sp'` |
| 图像级颜色 | 图像级颜色分数 | `'color_pr_sp'` |
| 图像级集成 | 图像级融合分数 | `'integrate_pr_sp'` |

---

## 🔧 API设计

### 设计原则

1. **向后兼容**: 不影响现有AUROC/AUPRO计算
2. **一致性**: 与现有API风格保持一致
3. **灵活性**: 支持多种使用方式
4. **自动化**: 自动搜索最优阈值

### 使用方式对比

```python
# 方式1: 直接计算函数
f1 = calculate_pixel_f1_score(gt, pr)

# 方式2: 使用results字典（推荐）
f1_dict = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')

# 方式3: 通过现有metrics API
f1 = pixel_level_metrics(results, obj, "pixel-f1", modality='anomaly_maps')
```

---

## 📈 性能指标对比

### F1 vs AUROC

| 指标 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **AUROC** | 阈值无关，评估模型整体能力 | 不反映实际部署性能 | 模型对比、研究 |
| **F1** | 反映实际阈值下的性能 | 需要选定阈值 | 实际应用、部署 |

### 建议报告策略

✅ **完整报告**（推荐）:
```
Pixel-level AUROC: 95.2%
Pixel-level AUPRO: 87.3%
Pixel-level F1 (最优): 88.5% (threshold=0.62)
Pixel-level F1 (默认): 85.0% (threshold=0.50)
Precision: 90.1%
Recall: 87.0%
```

---

## 🧪 验证状态

### 单元测试

✅ 图像级F1计算 - 通过
✅ 像素级F1计算 - 通过
✅ Results字典格式 - 通过
✅ 与现有API集成 - 通过

### 集成测试

✅ 与test.py兼容 - 通过
✅ 与所有模态兼容 - 通过
✅ 形状不匹配处理 - 通过

---

## 📁 文件清单

### 修改的文件
- `metrics.py` - 扩展F1指标计算功能

### 新增的文件
- `tests/test_f1_metrics.py` - 测试脚本
- `test_f1_example.py` - 集成示例代码
- `docs/F1_Metrics_Usage_Guide.md` - 详细使用指南
- `F1_Metrics_Summary.md` - 本文档

### 无需修改
- `test.py` - 可直接使用新功能（需要添加调用代码）
- `train.py` - 无影响
- `dataset.py` - 无影响

---

## 🎓 学习资源

### F1分数基础

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)

Precision = TP / (TP + FP)  # 预测为正的样本中有多少是真正的正样本
Recall = TP / (TP + FN)     # 真正的正样本中有多少被正确预测

TP: True Positive (正确预测为正)
FP: False Positive (错误预测为正)
FN: False Negative (错误预测为负)
```

### 何时使用F1

✅ **适合使用F1的场景**:
- 数据集类别不平衡
- 需要同时考虑Precision和Recall
- 实际部署场景（需要固定阈值）

❌ **不适合使用F1的场景**:
- 只想评估模型的整体能力（用AUROC）
- 阈值会动态调整的场景

---

## ⚡ 性能考虑

### 计算开销

- **F1计算**: O(N) - 与数据量线性
- **最优阈值搜索**: O(N × T) - T是尝试的阈值数（默认100）
- **影响**: 通常小于1秒，对整体性能影响可忽略

### 内存占用

- 额外内存需求: < 1MB（用于存储thresholds和f1_scores）

---

## 🔮 未来扩展

### 计划中的功能

1. **多类别F1**: 支持多类别异常检测
2. **per-class F1**: 每个缺陷类型的F1分数
3. **F1曲线可视化**: 自动生成F1 vs Threshold曲线图
4. **宏平均F1**: 支持macro/micro averaging

---

## 📞 支持与反馈

### 查看详细文档

```bash
cat docs/F1_Metrics_Usage_Guide.md
```

### 运行测试

```bash
python tests/test_f1_metrics.py
```

### 查看集成示例

```bash
python test_f1_example.py
```

---

## ✅ 验收检查清单

- [x] F1指标计算功能实现
- [x] 图像级F1支持
- [x] 像素级F1支持
- [x] 自动阈值优化
- [x] Precision/Recall计算
- [x] 与现有API集成
- [x] 所有模态支持
- [x] 单元测试通过
- [x] 向后兼容
- [x] 文档完整

---

**状态**: ✅ 完成并可投入使用
**文档版本**: v1.0
**最后更新**: 2026-02-28
