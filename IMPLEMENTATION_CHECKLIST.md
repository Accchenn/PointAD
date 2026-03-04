# 多类型异常检测实施任务清单

**项目**: PointAD多类别异常检测
**开始日期**: 2026-02-28
**预计完成**: 4周后

---

## 使用说明

- [ ] 任务未开始
- [x] 任务已完成
- [~] 任务进行中

---

## Week 1: 数据准备与探索

### Day 1-2: 数据集分析
- [ ] 运行 `python scripts/analyze_dataset.py`
- [ ] 生成 `docs/dataset_statistics.json`
- [ ] 确认所有产品类别的缺陷类型
- [ ] 分析缺陷类型分布

**检查点**: 数据集统计文件生成完成

---

### Day 3: 配置文件创建
- [x] 创建 `configs/defect_taxonomy_mvtec3d.py`
- [ ] 测试配置文件: `python configs/defect_taxonomy_mvtec3d.py`
- [ ] 确认所有产品类别配置正确

**检查点**: 配置文件运行无错误

---

### Day 4-5: 数据加载器修改
- [ ] 修改 `dataset.py` 添加 multi_class 参数
- [ ] 添加 defect_type 字段返回
- [ ] 添加 img_mask_multi_class 返回
- [ ] 测试数据加载功能

**检查点**: 数据加载测试通过

---

## Week 2: 提示工程与模型改造

### Day 1: 多类别提示生成器
- [ ] 创建 `prompts/multi_class_prompts_mvtec3d.py`
- [ ] 实现所有产品类别的提示生成
- [ ] 为每种缺陷类型设计描述文本

**检查点**: 提示生成器创建完成

---

### Day 2: 提示生成测试
- [ ] 创建 `tests/test_prompt_generation.py`
- [ ] 测试所有产品类别的提示生成
- [ ] 验证提示文本质量

**检查点**: 提示测试通过

---

### Day 3: 文本编码测试
- [ ] 测试CLIP文本编码功能
- [ ] 验证编码后的特征维度
- [ ] 保存文本特征供后续使用

**检查点**: 文本编码测试通过

---

### Day 4-5: 多类别训练脚本
- [ ] 创建 `train_multi_class.py`
- [ ] 实现多类别损失函数
- [ ] 实现多类别相似度计算
- [ ] 添加checkpoint保存功能

**检查点**: 训练脚本创建完成

---

### Day 6-Week 3 Day 2: 多类别测试脚本
- [ ] 创建 `test_multi_class.py`
- [ ] 实现多类别推理
- [ ] 实现结果保存功能
- [ ] 创建测试shell脚本

**检查点**: 测试脚本创建完成

---

## Week 3: 评估指标实现

### Day 4: 多类别评估指标
- [ ] 创建 `metrics_multi_class.py`
- [ ] 实现 pixel_level_multi_class_metrics
- [ ] 实现 compute_defect_type_statistics
- [ ] 实现 print_multi_class_results_table

**检查点**: 评估指标实现完成

---

### Day 5: 评估指标测试
- [ ] 测试所有评估函数
- [ ] 验证指标计算正确性
- [ ] 生成示例评估报告

**检查点**: 评估指标测试通过

---

## Week 4: 测试与优化

### Day 1-2: 单产品验证
- [ ] 训练 bagel 类别
- [ ] 测试 bagel 类别
- [ ] 分析bagel结果
- [ ] 达到验收标准

**检查点**: 单产品验证通过

---

### Day 3-4: 全产品测试
- [ ] 创建批量训练脚本
- [ ] 训练所有10个产品类别
- [ ] 测试所有产品类别
- [ ] 生成性能对比报告

**检查点**: 全产品测试完成

---

### Day 5: 性能分析与优化
- [ ] 分析各产品性能
- [ ] 分析各缺陷类型识别难度
- [ ] 失败案例分析
- [ ] 生成最终报告

**检查点**: 性能分析报告完成

---

## 验收标准

### 功能验收
- [ ] 支持10个产品类别的多类别检测
- [ ] 正确处理4-6个缺陷类别
- [ ] 训练和测试流程完整

### 性能验收
- [ ] 平均mIoU > 50%
- [ ] 平均AUROC (per-class) > 80%
- [ ] 平均AP (per-class) > 70%
- [ ] 最小类别AP > 50%

### 代码质量验收
- [ ] 代码符合PEP8规范
- [ ] 关键函数有文档字符串
- [ ] 通过所有单元测试

---

## 文件清单

### 新增文件
- [ ] `configs/defect_taxonomy_mvtec3d.py` ✓
- [ ] `scripts/analyze_dataset.py` ✓
- [ ] `prompts/multi_class_prompts_mvtec3d.py`
- [ ] `train_multi_class.py`
- [ ] `test_multi_class.py`
- [ ] `metrics_multi_class.py`
- [ ] `scripts/train_all_products.sh`
- [ ] `scripts/test_all_products.sh`
- [ ] `tests/test_prompt_generation.py`

### 修改文件
- [ ] `dataset.py` - 添加多类别支持
- [ ] `loss.py` - 添加多类别损失
- [ ] `prompt_ensemble.py` - 添加多类别提示支持

### 文档文件
- [x] `Multi_Class_Anomaly_Detection_Development_Plan.md`
- [x] `Implementation_Steps_Multi_Class_Anomaly_Detection.md`
- [ ] `docs/dataset_statistics.json`
- [ ] `docs/defect_analysis_report.md`
- [ ] `docs/performance_comparison.md`

---

## 快速启动命令

```bash
# 1. 分析数据集
python scripts/analyze_dataset.py

# 2. 测试提示生成
python tests/test_prompt_generation.py

# 3. 训练单个产品
python train_multi_class.py \
    --train_dataset_name bagel \
    --save_path ./exps/multi_class/bagel/ \
    --epoch 10

# 4. 测试单个产品
python test_multi_class.py \
    --train_class bagel \
    --checkpoint_path ./exps/multi_class/bagel/epoch_10.pth \
    --save_path ./results/multi_class/bagel/

# 5. 批量训练所有产品
bash scripts/train_all_products.sh
```

---

## 常见问题

### Q1: 如何添加新的产品类别？
A: 在 `configs/defect_taxonomy_mvtec3d.py` 中添加新的产品配置

### Q2: 如何调整类别权重？
A: 在 `loss.py` 修改 `alpha` 参数或在训练脚本中调整类别权重

### Q3: 训练不收敛怎么办？
A: 1) 降低学习率 2) 检查数据标签 3) 调整损失函数权重

### Q4: 如何提高某一类别的性能？
A: 1) 增加该类别的提示数量 2) 调整类别权重 3) 数据增强

---

## 进度跟踪

**当前进度**: Week 1, Day 1
**已完成**: 2/50 (4%)
**预计剩余**: 26天

---

**最后更新**: 2026-02-28
**下次更新**: 每日结束更新任务状态
