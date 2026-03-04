# PointAD 多类型异常检测实施步骤

**基于 MVTec-3D 数据集的实际缺陷类型**
**制定日期**: 2026-02-28
**预计总工期**: 4-5周

---

## 📊 数据集实际缺陷类型分析

### MVTec-3D 数据集缺陷类型统计

| 产品类别 | 缺陷类型 | 数量 | 实际缺陷列表 |
|---------|---------|------|-------------|
| **bagel** | 5类 | good, combined, contamination, crack, hole |
| **cable_gland** | 5类 | good, bent, cut, hole, thread |
| **carrot** | 6类 | good, combined, contamination, crack, cut, hole |
| **cookie** | 5类 | good, combined, contamination, crack, hole |
| **dowel** | 5类 | good, bent, combined, contamination, cut |
| **foam** | 5类 | good, color, combined, contamination, cut |
| **peach** | 5类 | good, combined, contamination, cut, hole |
| **potato** | 5类 | good, combined, contamination, cut, hole |
| **rope** | 4类 | good, contamination, cut, open |
| **tire** | 5类 | good, combined, contamination, cut, hole |

### 所有缺陷类型汇总（去重后10种）

| 缺陷ID | 缺陷名称 | 英文描述 | 出现频率 |
|--------|---------|---------|----------|
| 0 | good | 正常 | 10/10 (100%) |
| 1 | combined | 组合缺陷 | 8/10 (80%) |
| 2 | contamination | 污染 | 9/10 (90%) |
| 3 | crack | 裂纹 | 3/10 (30%) |
| 4 | cut | 切割 | 8/10 (80%) |
| 5 | hole | 孔洞 | 6/10 (60%) |
| 6 | bent | 弯曲 | 2/10 (20%) |
| 7 | thread | 螺纹问题 | 1/10 (10%) |
| 8 | color | 颜色异常 | 1/10 (10%) |
| 9 | open | 开口 | 1/10 (10%) |

---

## 🎯 实施策略

### 策略选择：产品类别特定的多类别分类
**理由**: 不同产品类别的缺陷类型不同，采用产品类别特定的分类器更合理

**示例**:
- bagel分类器: [good, combined, contamination, crack, hole] - 5类
- cable_gland分类器: [good, bent, cut, hole, thread] - 5类
- rope分类器: [good, contamination, cut, open] - 4类

---

## 📋 详细实施步骤

## 【阶段一】数据准备与探索（Week 1）

### Step 1.1: 数据集探索与分析（Day 1-2）

**任务**: 生成完整的数据集统计报告

**执行脚本**:
```bash
cd /mnt/chenxuan/cbujjpt/repos_dev/PointAD
python scripts/analyze_dataset.py
```

**实现文件**: `scripts/analyze_dataset.py`
```python
import os
import json
from collections import defaultdict

def analyze_mvtec3d_dataset(root_path):
    """分析MVTec-3D数据集"""
    results = {}

    for product in os.listdir(root_path):
        product_path = os.path.join(root_path, product)
        if not os.path.isdir(product_path):
            continue

        test_path = os.path.join(product_path, 'test')
        if not os.path.exists(test_path):
            continue

        # 获取所有缺陷类型
        defect_types = os.listdir(test_path)
        defect_types.remove('good') if 'good' in defect_types else None
        defect_types = ['good'] + sorted(defect_types)

        # 统计每个类型的样本数量
        sample_counts = {}
        for defect_type in defect_types:
            defect_path = os.path.join(test_path, defect_type, 'xyz')
            if os.path.exists(defect_path):
                sample_counts[defect_type] = len(os.listdir(defect_path))

        results[product] = {
            'defect_types': defect_types,
            'num_classes': len(defect_types),
            'sample_counts': sample_counts,
            'total_samples': sum(sample_counts.values())
        }

    # 生成统计报告
    print("=" * 80)
    print("MVTec-3D 数据集分析报告")
    print("=" * 80)

    for product, info in sorted(results.items()):
        print(f"\n【{product}】")
        print(f"  类别数量: {info['num_classes']}")
        print(f"  缺陷类型: {', '.join(info['defect_types'])}")
        print(f"  样本分布:")
        for defect, count in info['sample_counts'].items():
            print(f"    - {defect}: {count} 张")
        print(f"  总样本数: {info['total_samples']}")

    # 保存为JSON
    with open('docs/dataset_statistics.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results

if __name__ == '__main__':
    analyze_mvtec3d_dataset('data/mvtec_3d_anomaly_detection')
```

**交付物**:
- [ ] `docs/dataset_statistics.json` - 数据集统计文件
- [ ] `docs/dataset_analysis_report.md` - 分析报告

---

### Step 1.2: 生成缺陷类型映射文件（Day 3）

**任务**: 创建产品类别到缺陷类型的映射配置

**实现文件**: `configs/defect_taxonomy_mvtec3d.py`
```python
"""
MVTec-3D 数据集缺陷类型分类体系
"""

# 全局缺陷类型定义（用于跨产品统计）
GLOBAL_DEFECT_TYPES = {
    0: 'good',            # 正常
    1: 'combined',        # 组合缺陷
    2: 'contamination',   # 污染
    3: 'crack',          # 裂纹
    4: 'cut',            # 切割
    5: 'hole',           # 孔洞
    6: 'bent',           # 弯曲
    7: 'thread',         # 螺纹问题
    8: 'color',          # 颜色异常
    9: 'open',           # 开口
}

# 产品类别特定的缺陷类型
PRODUCT_DEFECT_TAXONOMY = {
    'bagel': {
        'defect_types': ['good', 'combined', 'contamination', 'crack', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'crack',
            4: 'hole'
        },
        # 缺陷描述（用于提示工程）
        'descriptions': {
            'good': 'flawless bagel, perfect bagel, unblemished bagel',
            'combined': 'bagel with combined defects, bagel with multiple defects',
            'contamination': 'bagel with contamination, dirty bagel, stained bagel',
            'crack': 'cracked bagel, bagel with crack defect',
            'hole': 'bagel with hole, bagel with holes'
        }
    },

    'cable_gland': {
        'defect_types': ['good', 'bent', 'cut', 'hole', 'thread'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'bent',
            2: 'cut',
            3: 'hole',
            4: 'thread'
        },
        'descriptions': {
            'good': 'flawless cable gland, perfect cable gland',
            'bent': 'bent cable gland, cable gland bent out of shape',
            'cut': 'cut cable gland, severed cable gland',
            'hole': 'cable gland with hole',
            'thread': 'cable gland with thread defect, threaded cable gland'
        }
    },

    'carrot': {
        'defect_types': ['good', 'combined', 'contamination', 'crack', 'cut', 'hole'],
        'num_classes': 6,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'crack',
            4: 'cut',
            5: 'hole'
        },
        'descriptions': {
            'good': 'flawless carrot, perfect carrot',
            'combined': 'carrot with combined defects',
            'contamination': 'carrot with contamination, dirty carrot',
            'crack': 'cracked carrot',
            'cut': 'cut carrot',
            'hole': 'carrot with hole'
        }
    },

    'cookie': {
        'defect_types': ['good', 'combined', 'contamination', 'crack', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'crack',
            4: 'hole'
        }
    },

    'dowel': {
        'defect_types': ['good', 'bent', 'combined', 'contamination', 'cut'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'bent',
            2: 'combined',
            3: 'contamination',
            4: 'cut'
        }
    },

    'foam': {
        'defect_types': ['good', 'color', 'combined', 'contamination', 'cut'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'color',
            2: 'combined',
            3: 'contamination',
            4: 'cut'
        },
        'descriptions': {
            'good': 'flawless foam, perfect foam',
            'color': 'foam with color defect, discolored foam',
            'combined': 'foam with combined defects',
            'contamination': 'foam with contamination',
            'cut': 'cut foam'
        }
    },

    'peach': {
        'defect_types': ['good', 'combined', 'contamination', 'cut', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'cut',
            4: 'hole'
        }
    },

    'potato': {
        'defect_types': ['good', 'combined', 'contamination', 'cut', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'cut',
            4: 'hole'
        }
    },

    'rope': {
        'defect_types': ['good', 'contamination', 'cut', 'open'],
        'num_classes': 4,
        'class_names': {
            0: 'good',
            1: 'contamination',
            2: 'cut',
            3: 'open'
        },
        'descriptions': {
            'good': 'flawless rope, perfect rope',
            'contamination': 'rope with contamination, dirty rope',
            'cut': 'cut rope',
            'open': 'rope with open defect, opened rope'
        }
    },

    'tire': {
        'defect_types': ['good', 'combined', 'contamination', 'cut', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'cut',
            4: 'hole'
        }
    }
}

def get_product_defect_info(product_name):
    """获取产品类别的缺陷信息"""
    if product_name not in PRODUCT_DEFECT_TAXONOMY:
        raise ValueError(f"Unknown product: {product_name}")
    return PRODUCT_DEFECT_TAXONOMY[product_name]

def get_all_products():
    """获取所有产品类别列表"""
    return list(PRODUCT_DEFECT_TAXONOMY.keys())

def get_defect_type_id(product_name, defect_name):
    """获取缺陷类型的ID"""
    info = get_product_defect_info(product_name)
    class_names = info['class_names']
    for id, name in class_names.items():
        if name == defect_name:
            return id
    raise ValueError(f"Defect type '{defect_name}' not found in product '{product_name}'")
```

**交付物**:
- [ ] `configs/defect_taxonomy_mvtec3d.py` - 缺陷分类体系配置

---

### Step 1.3: 更新数据集加载器（Day 4-5）

**任务**: 修改 `dataset.py` 以支持多类别标签

**实现**: 在 `dataset.py` 中添加多类别支持
```python
# dataset.py - 添加多类别支持

import configs.defect_taxonomy_mvtec3d as defect_taxonomy

class Dataset(data.Dataset):
    def __init__(self, root, transform, target_transform, target_transform_pc,
                 dataset_name, train_dataset_name=None, point_size=336,
                 is_all=False, mode='test', multi_class=False):  # 新增multi_class参数
        # ... 原有代码 ...

        self.multi_class = multi_class

    def __getitem__(self, index):
        data = self.data_all[index]

        # ... 原有代码 ...

        img = Image.open(os.path.join(self.root, data['img_path']))
        gt_mask = ...  # 原有的mask加载逻辑

        # ===== 新增：多类别标签处理 =====
        if self.multi_class:
            # 获取产品类别和缺陷类型
            cls_name = data['cls_name']
            defect_type_name = data['specie_name']  # 从路径中获取，如 "crack", "cut" 等

            # 转换为类别ID
            defect_info = defect_taxonomy.get_product_defect_info(cls_name)
            defect_id = defect_info['class_names_inverse'][defect_type_name]

            # 将mask转换为多类别标签
            # 原来: 0=正常, 1=异常
            # 现在: 0=good, 1=defect_type_1, 2=defect_type_2, ...
            gt_mask_multi = gt_mask.clone()
            gt_mask_multi[gt_mask > 0.5] = defect_id
            gt_mask_multi[gt_mask <= 0.5] = 0

            return {
                'img': img,
                'd2_render_img': ...,
                'd2_3d_cor': ...,
                'img_mask': gt_mask,  # 保留二元mask（向后兼容）
                'img_mask_multi_class': gt_mask_multi,  # 新增：多类别mask
                'cls_name': cls_name,
                'anomaly': data['anomaly'],  # 保留二元标签
                'defect_type': defect_id,  # 新增：缺陷类型ID
                'defect_name': defect_type_name,  # 新增：缺陷类型名称
                'num_classes': defect_info['num_classes']  # 新增：类别总数
            }
        else:
            # 原有的返回逻辑（向后兼容）
            return {
                'img': img,
                'img_mask': gt_mask,
                'cls_name': cls_name,
                'anomaly': data['anomaly'],
                # ... 其他字段 ...
            }
```

**交付物**:
- [ ] 修改后的 `dataset.py`（向后兼容）
- [ ] 数据加载测试脚本

---

## 【阶段二】提示工程实现（Week 2, Day 1-3）

### Step 2.1: 创建多类别提示生成器（Day 1）

**实现文件**: `prompts/multi_class_prompts_mvtec3d.py`
```python
"""
MVTec-3D 多类别文本提示生成器
"""

import torch
import configs.defect_taxonomy_mvtec3d as defect_taxonomy
from prompts.prompt_ensemble import encode_text_with_prompt_ensemble

def generate_multi_class_prompts_for_product(product_name):
    """
    为特定产品类别生成多类别提示

    Args:
        product_name: 产品名称，如 'bagel', 'cable_gland' 等

    Returns:
        dict: 包含所有类别的提示文本
    """
    defect_info = defect_taxonomy.get_product_defect_info(product_name)
    defect_types = defect_info['defect_types']

    prompts = {}

    # 正常类别提示
    prompts['normal'] = [
        f'flawless {product_name}',
        f'perfect {product_name}',
        f'unblemished {product_name}',
        f'{product_name} without defect',
        f'{product_name} without damage',
        f'{product_name} in pristine condition',
        f'{product_name} with no imperfections',
        f'{product_name} with ideal quality',
        f'good {product_name}',
        f'intact {product_name}'
    ]

    # 各缺陷类型提示
    defect_descriptions = defect_info.get('descriptions', {})

    for defect_type in defect_types[1:]:  # 跳过 'good'
        if defect_type in defect_descriptions:
            # 使用预定义的描述
            prompts[defect_type] = defect_descriptions[defect_type].split(', ')
        else:
            # 根据缺陷类型名称生成通用提示
            prompts[defect_type] = generate_generic_defect_prompts(
                product_name, defect_type
            )

    return prompts


def generate_generic_defect_prompts(product_name, defect_type):
    """为缺陷类型生成通用提示"""
    prompts = [
        f'{product_name} with {defect_type} defect',
        f'{defect_type} {product_name}',
        f'{product_name} has {defect_type}',
        f'defective {product_name} with {defect_type}',
        f'flawed {product_name} with {defect_type}',
    ]

    # 特殊处理一些常见缺陷类型
    defect_mappings = {
        'crack': [f'cracked {product_name}', f'{product_name} with cracks'],
        'cut': [f'cut {product_name}', f'{product_name} is cut', f'severed {product_name}'],
        'hole': [f'{product_name} with hole', f'{product_name} has holes'],
        'bent': [f'bent {product_name}', f'{product_name} is bent', f'deformed {product_name}'],
        'contamination': [
            f'{product_name} with contamination',
            f'dirty {product_name}',
            f'stained {product_name}',
            f'{product_name} with dirt'
        ],
        'combined': [
            f'{product_name} with combined defects',
            f'{product_name} with multiple defects',
            f'{product_name} has several issues'
        ],
        'color': [
            f'{product_name} with color defect',
            f'discolored {product_name}',
            f'{product_name} with wrong color'
        ]
    }

    if defect_type in defect_mappings:
        prompts.extend(defect_mappings[defect_type])

    return prompts


def encode_multi_class_text_features(model, product_names, tokenizer, device):
    """
    编码多类别文本特征

    Args:
        model: CLIP模型
        product_names: 产品名称列表
        tokenizer: 文本tokenizer
        device: 设备

    Returns:
        dict: {product_name: {features: tensor, class_names: list}}
    """
    text_features_dict = {}

    for product_name in product_names:
        # 获取该产品的所有类别提示
        prompts = generate_multi_class_prompts_for_product(product_name)
        defect_info = defect_taxonomy.get_product_defect_info(product_name)
        defect_types = defect_info['defect_types']

        # 为每个类别编码文本特征
        all_features = []
        for defect_type in defect_types:
            if defect_type == 'good':
                type_prompts = prompts['normal']
            else:
                type_prompts = prompts.get(defect_type, generate_generic_defect_prompts(product_name, defect_type))

            # 编码该类别的所有提示
            class_features = encode_text_with_prompt_ensemble(
                model, type_prompts, tokenizer, device
            )  # 形状: (num_prompts, embed_dim)

            # 平均池化所有提示
            class_feature = class_features.mean(dim=0, keepdim=True)  # (1, embed_dim)
            all_features.append(class_feature)

        # 拼接所有类别的特征
        # 形状: (num_classes, embed_dim)
        all_features_tensor = torch.cat(all_features, dim=0)

        text_features_dict[product_name] = {
            'features': all_features_tensor,
            'class_names': defect_types,
            'num_classes': len(defect_types)
        }

    return text_features_dict


# 示例使用
if __name__ == '__main__':
    # 测试提示生成
    product = 'bagel'
    prompts = generate_multi_class_prompts_for_product(product)

    print(f"=== {product.upper()} 提示示例 ===")
    for defect_type, type_prompts in prompts.items():
        print(f"\n【{defect_type}】")
        for prompt in type_prompts[:3]:  # 只显示前3个
            print(f"  - {prompt}")
```

**交付物**:
- [ ] `prompts/multi_class_prompts_mvtec3d.py`
- [ ] 提示生成测试脚本

---

### Step 2.2: 测试提示生成（Day 2）

**测试脚本**: `tests/test_prompt_generation.py`
```python
import sys
sys.path.append('.')

import torch
from prompts.multi_class_prompts_mvtec3d import (
    generate_multi_class_prompts_for_product,
    encode_multi_class_text_features
)

def test_prompt_generation():
    """测试提示生成功能"""
    print("=" * 80)
    print("测试多类别提示生成")
    print("=" * 80)

    # 测试所有产品类别
    products = ['bagel', 'cable_gland', 'rope']

    for product in products:
        print(f"\n【{product}】")
        prompts = generate_multi_class_prompts_for_product(product)

        print(f"类别数量: {len(prompts)}")
        for defect_type, type_prompts in prompts.items():
            print(f"  {defect_type}: {len(type_prompts)} prompts")
            print(f"    示例: {type_prompts[0]}")

    print("\n✓ 提示生成测试通过")

def test_text_encoding():
    """测试文本编码（需要CLIP模型）"""
    try:
        import open_clip

        print("\n" + "=" * 80)
        print("测试文本特征编码")
        print("=" * 80)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, tokenizer = open_clip.create_model_and_transforms(
            'ViT-L-14-336', pretrained='laion400m_e32'
        )
        model = model.to(device)

        # 测试单个产品
        product = 'bagel'
        text_features = encode_multi_class_text_features(
            model, [product], tokenizer, device
        )

        print(f"\n【{product}】")
        print(f"特征形状: {text_features[product]['features'].shape}")
        print(f"类别名称: {text_features[product]['class_names']}")
        print(f"类别数量: {text_features[product]['num_classes']}")

        print("\n✓ 文本编码测试通过")

    except Exception as e:
        print(f"\n✗ 文本编码测试失败: {e}")

if __name__ == '__main__':
    test_prompt_generation()
    test_text_encoding()
```

**执行测试**:
```bash
python tests/test_prompt_generation.py
```

**交付物**:
- [ ] 测试脚本
- [ ] 测试报告

---

## 【阶段三】模型修改与训练（Week 2-3, Day 4-Week 3 Day 3）

### Step 3.1: 创建多类别训练脚本（Day 4-5）

**实现文件**: `train_multi_class.py`
```python
"""
多类别异常检测训练脚本
"""

import torch
import torch.nn as nn
import argparse
from tqdm import tqdm
import AnomalyCLIP_lib
from dataset import Dataset
from prompts.multi_class_prompts_mvtec3d import encode_multi_class_text_features
from loss import MultiClassFocalLoss, MultiClassDiceLoss, CombinedMultiClassLoss
from logger import get_logger
import os

def train_multi_class(args):
    """多类别异常检测训练"""

    # 1. 初始化
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger = get_logger(args.save_path)

    # 2. 加载CLIP模型
    AnomalyCLIP_parameters = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx
    }
    model, _ = AnomalyCLIP_lib.load(
        "ViT-L/14@336px", device=device, design_details=AnomalyCLIP_parameters
    )

    # 3. 获取缺陷类型信息
    from configs.defect_taxonomy_mvtec3d import get_product_defect_info
    defect_info = get_product_defect_info(args.train_dataset_name)
    num_classes = defect_info['num_classes']
    class_names = defect_info['defect_types']

    logger.info(f"训练产品: {args.train_dataset_name}")
    logger.info(f"类别数量: {num_classes}")
    logger.info(f"类别列表: {class_names}")

    # 4. 编码多类别文本特征
    tokenizer = ...  # 获取tokenizer
    text_features_dict = encode_multi_class_text_features(
        model, [args.train_dataset_name], tokenizer, device
    )
    text_features = text_features_dict[args.train_dataset_name]['features']
    # 形状: (num_classes, embed_dim)

    # 5. 准备数据集
    preprocess, target_transform, target_transform_pc = get_transform(args)
    train_data = Dataset(
        root=args.train_data_path,
        transform=preprocess,
        target_transform=target_transform,
        target_transform_pc=target_transform_pc,
        dataset_name=args.dataset,
        train_dataset_name=args.train_dataset_name,
        point_size=args.point_size,
        multi_class=True  # 启用多类别模式
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True
    )

    # 6. 初始化Prompt Learner
    from prompt_ensemble import AnomalyCLIP_PromptLearner
    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), AnomalyCLIP_parameters)
    prompt_learner.to(device)
    model.to(device)

    # 7. 初始化多类别损失函数
    criterion = CombinedMultiClassLoss(
        num_classes=num_classes,
        focal_weight=0.5,
        dice_weight=0.5,
        alpha=0.25,  # 可根据类别频率调整
        gamma=2
    )

    # 8. 优化器
    optimizer = torch.optim.Adam(
        list(prompt_learner.parameters()),
        lr=args.learning_rate,
        betas=(0.5, 0.999)
    )

    # 9. 训练循环
    model.eval()
    prompt_learner.train()

    for epoch in range(args.epoch):
        epoch_loss = 0

        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{args.epoch}")
        for items in pbar:
            # 获取数据
            img = items['img'].to(device)
            gt_mask_multi_class = items['img_mask_multi_class'].to(device)  # (B, H, W)
            render_image = items['d2_render_img'].to(device)

            # 前向传播
            with torch.no_grad():
                image_features = model.encode_image(img)
                patch_tokens = model.visual.encode_image_patch_tokens(render_image, args.features_list)

            # 计算多类别相似度
            for layer_idx, patch_token in enumerate(patch_tokens):
                # patch_token: (B*nv, L, dim)
                B, L, dim = patch_token.shape

                # 计算与所有类别文本特征的相似度
                # text_features: (num_classes, embed_dim)
                similarity = torch.matmul(
                    patch_token, text_features.T  # (B*nv, L, num_classes)
                ) * 100.

                # Reshape and interpolate
                similarity = similarity.view(B, -1, num_classes)  # (B, L, num_classes)
                H = int(np.sqrt(L))
                similarity = similarity.permute(0, 2, 1).reshape(B, num_classes, H, H)
                anomaly_map = torch.nn.functional.interpolate(
                    similarity, size=(args.image_size, args.image_size),
                    mode='bilinear', align_corners=True
                )
                anomaly_map = torch.softmax(anomaly_map, dim=1)  # (B, num_classes, H, W)

                # 计算损失
                loss = criterion(anomaly_map, gt_mask_multi_class)

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = epoch_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch+1}: Average Loss = {avg_loss:.4f}")

        # 保存checkpoint
        if (epoch + 1) % args.save_freq == 0:
            save_path = os.path.join(args.save_path, f'epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'prompt_learner': prompt_learner.state_dict(),
                'optimizer': optimizer.state_dict(),
                'loss': avg_loss,
                'class_names': class_names,
                'num_classes': num_classes
            }, save_path)
            logger.info(f"Saved checkpoint to {save_path}")

    logger.info("Training completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # 基本参数
    parser.add_argument("--dataset", type=str, default="mvtec_pc_3d_rgb")
    parser.add_argument("--train_data_path", type=str, default="data/mvtec_3d_anomaly_detection")
    parser.add_argument("--train_dataset_name", type=str, required=True, help="产品类别，如 bagel")
    parser.add_argument("--save_path", type=str, required=True)

    # 模型参数
    parser.add_argument("--features_list", type=int, nargs="+", default=[24])
    parser.add_argument("--image_size", type=int, default=336)
    parser.add_argument("--point_size", type=int, default=18)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--t_n_ctx", type=int, default=4)

    # 训练参数
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epoch", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--save_freq", type=int, default=5)

    args = parser.parse_args()
    train_multi_class(args)
```

**交付物**:
- [ ] `train_multi_class.py`
- [ ] 训练shell脚本 `train_multi_class.sh`

---

### Step 3.2: 创建多类别测试脚本（Day 6-Week 3 Day 2）

**实现文件**: `test_multi_class.py`
```python
"""
多类别异常检测测试脚本
"""

import torch
import argparse
import numpy as np
from tqdm import tqdm
from dataset import Dataset
from prompts.multi_class_prompts_mvtec3d import encode_multi_class_text_features
from metrics_multi_class import (
    pixel_level_multi_class_metrics,
    compute_defect_type_statistics,
    print_multi_class_results_table
)
import AnomalyCLIP_lib
import json
import os

def test_multi_class(args):
    """多类别异常检测测试"""

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 加载模型
    AnomalyCLIP_parameters = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx
    }
    model, _ = AnomalyCLIP_lib.load(
        "ViT-L/14@336px", device=device, design_details=AnomalyCLIP_parameters
    )

    # 2. 加载checkpoint
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    class_names = checkpoint['class_names']
    num_classes = checkpoint['num_classes']

    print(f"类别数量: {num_classes}")
    print(f"类别列表: {class_names}")

    # 3. 编码文本特征
    tokenizer = ...  # 获取tokenizer
    text_features_dict = encode_multi_class_text_features(
        model, [args.train_class], tokenizer, device
    )
    text_features = text_features_dict[args.train_class]['features']

    # 4. 准备测试数据
    preprocess, target_transform, target_transform_pc = get_transform(args)
    test_data = Dataset(
        root=args.data_path,
        transform=preprocess,
        target_transform=target_transform,
        target_transform_pc=target_transform_pc,
        dataset_name=args.dataset,
        mode='test',
        is_all=True,
        point_size=args.point_size,
        multi_class=True
    )
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)

    # 5. 存储结果
    results = {}

    for items in tqdm(test_dataloader, desc="Testing"):
        cls_name = items['cls_name'][0]
        defect_name = items['defect_name'][0]

        if cls_name not in results:
            results[cls_name] = {
                'multi_class_gt': [],
                'multi_class_pred': [],
                'pred_probs': [],
                'num_classes': num_classes,
                'class_names': class_names
            }

        # 获取数据
        img = items['img'].to(device)
        gt_mask = items['img_mask_multi_class'].to(device)  # (1, H, W)
        render_image = items['d2_render_img'].to(device)

        # 推理
        with torch.no_grad():
            patch_tokens = model.visual.encode_image_patch_tokens(render_image, args.features_list)

            # 计算多类别相似度
            for patch_token in patch_tokens:
                similarity = torch.matmul(patch_token, text_features.T) * 100.
                # ... 处理逻辑同训练 ...
                pred_probs = torch.softmax(similarity, dim=-1)  # (1, num_classes, H, W)

                # 获取预测类别
                pred_class = torch.argmax(pred_probs, dim=1)  # (1, H, W)

                # 保存结果
                results[cls_name]['multi_class_gt'].append(gt_mask.cpu().numpy())
                results[cls_name]['multi_class_pred'].append(pred_class.cpu().numpy())
                results[cls_name]['pred_probs'].append(pred_probs.cpu().numpy())

    # 6. 计算评估指标
    print("\n" + "=" * 80)
    print("多类别异常检测评估结果")
    print("=" * 80)

    defect_stats = compute_defect_type_statistics(results, args.dataset)
    print_multi_class_results_table(results, args.dataset)

    # 7. 保存结果
    result_path = os.path.join(args.save_path, 'test_results.json')
    with open(result_path, 'w') as f:
        json.dump(defect_stats, f, indent=2)

    print(f"\n结果已保存到: {result_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # ... 参数定义 ...
    args = parser.parse_args()
    test_multi_class(args)
```

**交付物**:
- [ ] `test_multi_class.py`
- [ ] 测试shell脚本 `test_multi_class.sh`

---

## 【阶段四】多类别评估指标（Week 3 Day 4-5）

### Step 4.1: 实现多类别评估指标（Day 4）

**实现文件**: `metrics_multi_class.py`
```python
"""
多类别异常检测评估指标
"""

from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    confusion_matrix
)
from sklearn.preprocessing import label_binarize
import numpy as np
from tabulate import tabulate

def pixel_level_multi_class_metrics(results, obj):
    """计算像素级多类别指标"""
    # ... 实现（见开发计划）...
    pass

def compute_defect_type_statistics(results, dataset_name):
    """按缺陷类型统计性能"""
    # ... 实现（见开发计划）...
    pass

def print_multi_class_results_table(results, dataset_name):
    """打印结果表格"""
    # ... 实现（见开发计划）...
    pass
```

**交付物**:
- [ ] `metrics_multi_class.py`
- [ ] 评估指标测试脚本

---

## 【阶段五】测试与优化（Week 4）

### Step 5.1: 单产品验证（Day 1-2）

**目标**: 在单个产品类别上验证多类别检测

**执行命令**:
```bash
# 训练
python train_multi_class.py \
    --dataset mvtec_pc_3d_rgb \
    --train_data_path data/mvtec_3d_anomaly_detection \
    --train_dataset_name bagel \
    --save_path ./exps/multi_class/bagel/ \
    --epoch 10 \
    --batch_size 4

# 测试
python test_multi_class.py \
    --dataset mvtec_pc_3d_rgb \
    --data_path data/mvtec_3d_anomaly_detection \
    --train_class bagel \
    --checkpoint_path ./exps/multi_class/bagel/epoch_10.pth \
    --save_path ./results/multi_class/bagel/
```

**验收标准**:
- [ ] 训练损失收敛
- [ ] 平均mIoU > 50%
- [ ] 每个缺陷类别AP > 60%

---

### Step 5.2: 全产品测试（Day 3-4）

**批量训练脚本**: `scripts/train_all_products.sh`
```bash
#!/bin/bash

DEVICE=0
EPOCH=10
BASE_SAVE_PATH="./exps/multi_class/"

PRODUCTS=("bagel" "cable_gland" "carrot" "cookie" "dowel" "foam" "peach" "potato" "rope" "tire")

for product in "${PRODUCTS[@]}"; do
    echo "Training ${product}..."

    SAVE_PATH="${BASE_SAVE_PATH}${product}/"

    CUDA_VISIBLE_DEVICES=${DEVICE} python train_multi_class.py \
        --dataset mvtec_pc_3d_rgb \
        --train_data_path data/mvtec_3d_anomaly_detection \
        --train_dataset_name ${product} \
        --save_path ${SAVE_PATH} \
        --epoch ${EPOCH} \
        --batch_size 4

    echo "Completed ${product}"
    echo "---"
done
```

**交付物**:
- [ ] 所有产品类别的训练脚本
- [ ] 性能对比报告

---

### Step 5.3: 性能分析与优化（Day 5）

**分析内容**:
- [ ] 各产品类别的性能对比
- [ ] 各缺陷类型的识别难度分析
- [ ] 失败案例分析
- [ ] 优化建议

**交付物**:
- [ ] 性能分析报告
- [ ] 可视化结果

---

## 📊 验收标准

### 功能验收
- [ ] 支持10个产品类别的多类别检测
- [ ] 正确处理4-6个缺陷类别
- [ ] 训练和测试流程完整

### 性能验收
| 指标 | 目标值 |
|------|--------|
| 平均mIoU | > 50% |
| 平均AUROC (per-class) | > 80% |
| 平均AP (per-class) | > 70% |
| 最小类别AP | > 50% |

---

## 📁 最终文件结构

```
PointAD/
├── configs/
│   └── defect_taxonomy_mvtec3d.py      # 缺陷分类体系
├── prompts/
│   └── multi_class_prompts_mvtec3d.py  # 多类别提示
├── train_multi_class.py                # 多类别训练
├── test_multi_class.py                 # 多类别测试
├── loss.py                             # 多类别损失
├── metrics_multi_class.py              # 多类别指标
├── dataset.py                          # 多类别数据加载
├── scripts/
│   ├── analyze_dataset.py              # 数据集分析
│   ├── train_all_products.sh           # 批量训练
│   └── test_all_products.sh            # 批量测试
├── tests/
│   └── test_prompt_generation.py       # 提示测试
├── docs/
│   ├── dataset_statistics.json         # 数据集统计
│   ├── defect_analysis_report.md       # 缺陷分析报告
│   └── performance_comparison.md       # 性能对比
└── results/
    └── multi_class/                    # 多类别结果
```

---

## ⏱️ 时间表总结

| 阶段 | 任务 | 时间 |
|------|------|------|
| Week 1 | 数据准备 | Day 1-5 |
| Week 2 | 提示工程 | Day 1-3 |
| Week 2-3 | 模型训练 | Day 4-Week 3 Day 3 |
| Week 3 | 评估指标 | Day 4-5 |
| Week 4 | 测试优化 | Day 1-5 |

**总计**: 4周

---

## 🚀 快速开始指南

### 第一步：分析数据集
```bash
python scripts/analyze_dataset.py
```

### 第二步：测试提示生成
```bash
python tests/test_prompt_generation.py
```

### 第三步：训练单个产品
```bash
python train_multi_class.py \
    --train_dataset_name bagel \
    --save_path ./exps/multi_class/bagel/
```

### 第四步：测试模型
```bash
python test_multi_class.py \
    --train_class bagel \
    --checkpoint_path ./exps/multi_class/bagel/epoch_10.pth
```

---

**文档版本**: v2.0 (基于实际数据集)
**最后更新**: 2026-02-28
