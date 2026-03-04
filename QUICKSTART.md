# 多类型异常检测快速开始指南

## 📋 前置准备

### 1. 验证数据集
```bash
# 检查数据集是否存在
ls data/mvtec_3d_anomaly_detection/

# 运行数据集分析
python scripts/analyze_dataset.py
```

### 2. 验证配置文件
```bash
# 查看缺陷分类体系
python configs/defect_taxonomy_mvtec3d.py
```

---

## 🚀 三步快速开始

### 第一步：测试提示生成（5分钟）

```bash
# 创建测试文件
cat > tests/test_prompt_generation.py << 'EOF'
import sys
sys.path.append('.')
from configs.defect_taxonomy_mvtec3d import print_defect_summary

print("测试缺陷分类体系配置...")
print_defect_summary()
print("\n✓ 配置文件测试通过！")
EOF

# 运行测试
python tests/test_prompt_generation.py
```

**预期输出**:
```
===============================================================================
MVTec-3D 数据集缺陷类型分类体系
===============================================================================

【bagel】
  类别数量: 5
  缺陷类型:
    0: good
    1: combined
    2: contamination
    3: crack
    4: hole
...

✓ 配置文件测试通过！
```

---

### 第二步：查看产品类别的详细信息（5分钟）

```python
# 在Python中运行
from configs.defect_taxonomy_mvtec3d import get_product_defect_info

# 查看bagel的详细信息
bagel_info = get_product_defect_info('bagel')
print(f"产品: bagel")
print(f"类别数量: {bagel_info['num_classes']}")
print(f"缺陷类型: {bagel_info['defect_types']}")
print(f"描述示例:")
for defect, desc in bagel_info['descriptions'].items():
    print(f"  {defect}: {desc}")
```

---

### 第三步：开始实施（按计划执行）

#### Week 1 任务清单

```bash
# Day 1: 数据集分析
python scripts/analyze_dataset.py

# Day 3: 验证配置
python configs/defect_taxonomy_mvtec3d.py

# Day 4-5: 测试数据加载器（需要先实现）
# python tests/test_dataset.py
```

---

## 📊 缺陷类型快速参考

### MVTec-3D 产品类别与缺陷类型

| 产品 | 缺陷类型 | 数量 |
|------|---------|------|
| bagel | good, combined, contamination, crack, hole | 5 |
| cable_gland | good, bent, cut, hole, thread | 5 |
| carrot | good, combined, contamination, crack, cut, hole | 6 |
| cookie | good, combined, contamination, crack, hole | 5 |
| dowel | good, bent, combined, contamination, cut | 5 |
| foam | good, color, combined, contamination, cut | 5 |
| peach | good, combined, contamination, cut, hole | 5 |
| potato | good, combined, contamination, cut, hole | 5 |
| rope | good, contamination, cut, open | 4 |
| tire | good, combined, contamination, cut, hole | 5 |

### 缺陷类型出现频率

| 缺陷类型 | 出现次数 | 频率 |
|---------|---------|------|
| good | 10/10 | 100% |
| combined | 8/10 | 80% |
| contamination | 9/10 | 90% |
| cut | 8/10 | 80% |
| hole | 6/10 | 60% |
| crack | 3/10 | 30% |
| bent | 2/10 | 20% |
| color | 1/10 | 10% |
| open | 1/10 | 10% |
| thread | 1/10 | 10% |

---

## 🔧 关键文件说明

### 配置文件

**`configs/defect_taxonomy_mvtec3d.py`**
- 定义所有产品类别的缺陷类型
- 每个缺陷类型的ID映射
- 缺陷描述文本（用于提示工程）

**使用方法**:
```python
from configs.defect_taxonomy_mvtec3d import (
    get_product_defect_info,
    get_defect_type_id,
    get_all_products
)

# 获取产品信息
info = get_product_defect_info('bagel')

# 获取缺陷类型ID
defect_id = get_defect_type_id('bagel', 'crack')  # 返回 3

# 获取所有产品
products = get_all_products()  # 返回所有产品列表
```

---

## 📝 开发模板

### 创建新的提示生成器

```python
# prompts/multi_class_prompts_mvtec3d.py

def generate_multi_class_prompts_for_product(product_name):
    """为产品生成多类别提示"""
    from configs.defect_taxonomy_mvtec3d import get_product_defect_info

    defect_info = get_product_defect_info(product_name)
    defect_types = defect_info['defect_types']

    prompts = {}

    # 正常类别
    prompts['normal'] = [
        f'flawless {product_name}',
        f'perfect {product_name}',
        f'{product_name} without defect'
    ]

    # 缺陷类别
    for defect_type in defect_types[1:]:  # 跳过good
        prompts[defect_type] = [
            f'{product_name} with {defect_type} defect',
            f'{defect_type} {product_name}',
            f'defective {product_name} with {defect_type}'
        ]

    return prompts

# 使用示例
prompts = generate_multi_class_prompts_for_product('bagel')
print(prompts['crack'])  # ['bagel with crack defect', 'crack bagel', ...]
```

---

## ✅ 验收检查清单

### 功能检查

- [ ] 配置文件能正常导入
- [ ] 能正确获取所有产品类别
- [ ] 能正确获取每个产品的缺陷类型
- [ ] 缺陷ID映射正确

### 数据检查

- [ ] 数据集路径正确
- [ ] 所有产品类别都存在
- [ ] 缺陷类型目录名称与配置一致

---

## 🐛 常见问题解决

### 问题1: ImportError: No module named 'configs'

**解决方法**:
```bash
# 方案1: 添加到Python路径
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 方案2: 在代码中添加
import sys
sys.path.append('.')
```

### 问题2: 产品类别不存在

**解决方法**:
```python
# 检查可用的产品
from configs.defect_taxonomy_mvtec3d import get_all_products
products = get_all_products()
print(products)  # 查看所有可用的产品
```

### 问题3: 缺陷类型ID错误

**解决方法**:
```python
# 查看该产品的所有缺陷类型
from configs.defect_taxonomy_mvtec3d import get_product_defect_info

info = get_product_defect_info('bagel')
print(info['class_names'])  # 查看ID到名称的映射
print(info['class_names_inverse'])  # 查看名称到ID的映射
```

---

## 📞 获取帮助

### 查看文档
```bash
# 查看详细实施计划
cat Implementation_Steps_Multi_Class_Anomaly_Detection.md

# 查看开发计划
cat Multi_Class_Anomaly_Detection_Development_Plan.md

# 查看任务清单
cat IMPLEMENTATION_CHECKLIST.md
```

### 查看MultiADS示例
```bash
# 查看MultiADS的多类别实现
ls third_party/MultiADS/prompts/
ls third_party/MultiADS/test_multi_defect.py
```

---

## 🎯 下一步行动

1. **今天**: 运行数据集分析，熟悉数据结构
2. **明天**: 开始实现数据加载器的多类别支持
3. **本周**: 完成提示工程实现
4. **下周**: 开始训练和测试

---

**更新日期**: 2026-02-28
**状态**: 准备就绪，可以开始实施
