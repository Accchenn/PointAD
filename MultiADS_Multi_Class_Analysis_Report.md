# MultiADS 多分类别异常检测方法分析报告

**项目来源**: [Bosch Research/MultiADS](https://github.com/boschresearch/MultiADS)
**论文**: MultiADS: Defect-aware Supervision for Multi-type Anomaly Detection and Segmentation in Zero-Shot Learning (ICCV 2025)
**分析日期**: 2025-02-27

---

## 一、项目概述

MultiADS 是首个超越二元"好/坏"检测的多类型异常检测框架，能够同时**检测、定位并标记**多种缺陷类型。与传统的二元异常检测不同，MultiADS 支持对图像中的不同缺陷类型进行细粒度分类和分割。

### 核心创新点

1. **多类型缺陷检测**: 从二元分类（正常/异常）扩展到多类别分类（正常/缺陷类型A/缺陷类型B/...）
2. **零样本学习**: 无需目标类别训练样本，利用 CLIP 的泛化能力
3. **缺陷感知监督 (Defect-aware Supervision)**: 通过文本提示学习不同缺陷类型的语义表示

---

## 二、多分类别测试流程分析

### 2.1 整体架构

```
输入图像 → CLIP编码器 → 可学习线性层 → 多类别文本提示 → 多类别相似度计算 → 缺陷分类+分割
                ↓                                                          ↓
            Patch Tokens                                         [正常, 缺陷A, 缺陷B, ...]
                ↓                                                          ↓
         多尺度特征融合                                            Softmax概率分布
                ↓
          异常热力图 (每个像素的类别概率)
```

### 2.2 测试流程 (`test_multi_defect.py`)

#### 步骤 1: 缺陷类别定义

MultiADS 针对不同数据集定义了详细的缺陷类别映射：

**MVTec-AD 数据集** (15个产品类别，21个缺陷类型):
```python
product_type2defect_type_mvtec = {
    'bottle': ['good', 'broken', 'contamination'],
    'cable': ['good', 'bent', 'misplaced', 'combined', 'cut', 'missing', 'poke'],
    'capsule': ['good', 'crack', 'faulty imprint','poke', 'scratch', 'squeeze'],
    # ... 更多产品类别
}
```

**VisA 数据集** (12个产品类别，19个缺陷类型):
```python
product_type2defect_type_visa = {
    'candle': ['normal', 'damage', 'weird wick', 'partical', 'melded', 'spot', 'extra', 'missing'],
    'capsules': ['normal', 'bubble'],
    'cashew': ['normal', 'scratch', 'breakage','burnt', 'stuck', 'hole', 'spot'],
    # ... 更多产品类别
}
```

**Real-IAD 数据集** (28个产品类别，10个缺陷类型):
```python
product_type2defect_type_real_iad = {
    'switch': ['good', 'missing', 'contamination', 'scratch'],
    'eraser': ['good', 'contamination', 'scratch', 'missing', 'pit'],
    # ... 26个更多产品类别
}
```

#### 步骤 2: 多类别文本提示生成

每个产品类别都有专用的提示工程文件（`prompts/prompt_ensemble_*.py`），为每种缺陷类型生成专门的文本描述：

```python
# prompts/prompt_ensemble_visa_19cls_single.py
normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', ...]
damage = ['{} has a damaged defect']
scratch = ['{} has a scratch defect']
breakage = ['{} with a breakage defect']
burnt = ['{} with a burnt defect']
hole = ['{} has a hole defect', 'a hole on {}']
missing = ['{} with a missing defect', 'flawed {} with something missing']
# ... 更多缺陷类型提示
```

**关键特点**:
- 每个缺陷类型都有独特的文本描述模板
- 使用提示集成（prompt ensemble）增强语义表示
- 将产品类别名称 `{}` 填充到提示模板中

#### 步骤 3: 多类别文本编码

```python
# 根据数据集选择相应的提示集成函数
if args.dataset == 'mvtec':
    text_prompts = encode_text_with_prompt_ensemble_mvtec(model, obj_list, tokenizer, device)
elif args.dataset == 'visa':
    text_prompts = encode_text_with_prompt_ensemble_visa(model, obj_list, tokenizer, device)
# ... 其他数据集
```

生成的文本提示形状:
- `text_prompts[cls_name]`: 形状为 `(num_defects, embed_dim)` 的张量
- 包含该产品类别的所有缺陷类型（包括"good"）

#### 步骤 4: 图像特征提取与Patch Tokens

```python
image_features, patch_tokens = model.encode_image(image, features_list)
# image_features: (B, embed_dim) - 全局图像特征
# patch_tokens: List[(B, L, dim_in)] - 多尺度patch特征列表
```

#### 步骤 5: 可学习线性层映射

```python
linearlayer = LinearLayer(model_configs['vision_cfg']['width'],
                         model_configs['embed_dim'],
                         len(features_list), args.model)
patch_tokens = linearlayer(patch_tokens)
# 将patch tokens映射到CLIP嵌入空间
```

**LinearLayer 结构** (`model.py`):
```python
class LinearLayer(nn.Module):
    def __init__(self, dim_in, dim_out, k, model):
        # k = len(features_list), 例如 [6, 12, 18, 24]
        self.fc = nn.ModuleList([nn.Linear(dim_in, dim_out) for i in range(k)])
```

#### 步骤 6: 多类别相似度计算

**图像级别分类**:
```python
text_features = text_prompts[cls_name]  # (num_defects, embed_dim)
text_probs = ((image_features @ text_features) * 100.).softmax(dim=-1)
# 形状: (B, num_defects)
```

**像素级别分割**:
```python
for layer in range(len(patch_tokens)):
    patch_tokens[layer] /= patch_tokens[layer].norm(dim=-1, keepdim=True)
    anomaly_map = ((patch_tokens[layer] @ text_features) * 100.)
    # 形状: (B, L, num_defects)
    # L: patch数量 (例如 24×24=576 for ViT-L/14@336)

    anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, C, H, H),
                                size=img_size, mode='bilinear', align_corners=True)
    anomaly_map = torch.softmax(anomaly_map, dim=1)
    # 形状: (B, num_defects, img_size, img_size)
    # 每个像素对每个缺陷类别的概率
```

#### 步骤 7: 多尺度特征融合

```python
anomaly_maps = []
for layer in range(len(patch_tokens)):
    # 计算每一层的anomaly_map
    anomaly_maps.append(anomaly_map.cpu().numpy())

anomaly_map = np.sum(anomaly_maps, axis=0)  # 多尺度叠加
```

#### 步骤 8: Ground Truth 处理

```python
# 将原始mask转换为多类别标签
for i in range(gt_mask.size(0)):
    gt_mask[i][gt_mask[i] > 0.5] = p_cls2d_cls[cls_name[i]].index(defects[defect_cls_id[i]])
    gt_mask[i][gt_mask[i] <= 0.5] = 0  # 0表示正常/背景
```

---

## 三、评估指标

### 3.1 多类别评估指标

MultiADS 使用以下多类别评估指标：

1. **AUROC (Area Under ROC Curve)**:
   ```python
   auroc_px = roc_auc_score(gt_px_b, pr_px, multi_class='ovr')
   # ovr: one-vs-rest 策略
   # 计算每个类别的AUROC，然后平均
   ```

2. **AP (Average Precision)**:
   ```python
   ap_px = average_precision_score(gt_px_b, pr_px, average='macro')
   # macro平均: 对每个类别计算AP后平均
   ```

3. **F1-Score**:
   ```python
   f1_px = f1_score(gt_px, np.argmax(pr_px, axis=-1), average='macro')
   # 对预测的类别标签计算F1分数
   ```

### 3.2 按缺陷类别统计

```python
# 为每个缺陷类型单独计算指标
auroc_px_per_defect_cls_all = {}  # 存储每个缺陷类别的AUROC
ap_px_per_defect_cls_all = {}      # 存储每个缺陷类别的AP
f1_px_per_defect_cls_all = {}      # 存储每个缺陷类别的F1

for i, auc in enumerate(roc_auc_per_class):
    defect_name = p_cls2d_cls[obj][i]
    auroc_px_per_defect_cls_all[defect_name].append(auc)
```

**输出示例**:
```
| defects        | auroc_px | f1_px | ap_px |
|:---------------|:---------|:------|:------|
| good           | 99.8     | 98.5  | 99.2  |
| scratch        | 92.3     | 87.6  | 90.1  |
| breakage       | 89.7     | 84.2  | 88.5  |
| burnt          | 91.2     | 86.8  | 89.3  |
| missing        | 88.5     | 82.1  | 86.7  |
```

---

## 四、与PointAD的对比

| 特性 | PointAD | MultiADS |
|------|---------|----------|
| **任务类型** | 3D点云异常检测 | 2D图像多类型异常检测 |
| **输出** | 二元（正常/异常） | 多类别（正常/缺陷A/缺陷B/...） |
| **数据类型** | 3D点云 + 2D渲染 | 2D图像 |
| **文本提示** | 学习式提示（PromptLearner） | 手工设计的多类别提示 |
| **分割粒度** | 二元分割 | 多类别语义分割 |
| **评估指标** | AUROC, AUPRO | AUROC, AP, F1 (多类别) |
| **数据集** | MVTec-3D, Eyecandies, Real3D-AD | MVTec-AD, VisA, MPDD, MAD, Real-IAD |

---

## 五、关键技术特点

### 5.1 缺陷感知的提示工程

MultiADS 为每个缺陷类型设计了专门的语言描述，利用 CLIP 的多语言理解能力：

```
正常: "flawless candle", "perfect candle", "candle without defect"
划痕: "candle has a scratch defect", "flawed candle with a scratch"
破损: "candle with a breakage defect", "broken candle"
缺失: "candle with a missing defect", "flawed candle with something missing"
```

### 5.2 产品类别到缺陷类型的映射

每个产品类别都有其特定的缺陷类型集合，反映了真实世界中的缺陷分布：

```python
# 例如：candle产品有8种缺陷类型
'candle': ['normal', 'damage', 'weird wick', 'partical',
           'melded', 'spot', 'extra', 'missing']

# 例如：capsules产品只有2种缺陷类型
'capsules': ['normal', 'bubble']
```

### 5.3 多尺度特征融合

使用 CLIP Vision Transformer 的多个中间层特征：
```python
features_list = [6, 12, 18, 24]  # 使用第6, 12, 18, 24层的patch tokens
```

每一层都通过可学习的线性层映射到嵌入空间，然后叠加。

### 5.4 数据集支持

MultiADS 支持6个工业异常检测数据集：

1. **MVTec-AD**: 15类别，21种缺陷类型
2. **VisA**: 12类别，19种缺陷类型（扩展版）
3. **MPDD**: 6类别，7种缺陷类型
4. **MAD-Real**: 10类别，3种缺陷类型
5. **MAD-Sim**: 20类别，4种缺陷类型
6. **Real-IAD**: 28类别，10种缺陷类型

---

## 六、实现细节

### 6.1 数据集加载

**VisaDatasetV2** - 支持多类别标签:
```python
class VisaDatasetV2(data.Dataset):
    def __getitem__(self, index):
        # 返回包含 'defect_cls' 字段的字典
        return {
            'img': img,
            'img_mask': img_mask,
            'cls_name': cls_name,
            'anomaly': anomaly,
            'img_path': ...,
            'defect_cls': defect_cls  # 缺陷类别名称
        }
```

### 6.2 Ground Truth 编码

```python
gt_defect = {
    'normal': 0, 'damage': 1, 'scratch': 2, 'breakage': 3,
    'burnt': 4, 'weird wick': 5, 'stuck': 6, 'crack': 7,
    'wrong place': 8, 'partical': 9, 'bubble': 10,
    'melded': 11, 'hole': 12, 'melt': 13, 'bent': 14,
    'spot': 15, 'extra': 16, 'chip': 17, 'missing': 18
}
```

### 6.3 损失函数 (训练阶段)

MultiADS 使用多类别分割损失：
```python
# Focal Loss - 处理类别不平衡
loss_focal = FocalLoss(alpha=0.25, gamma=2)

# Dice Loss - 多类别分割
loss_dice = DiceLoss(
    from_logits=True,
    smooth=1e-7,
    alpha=0.5,  # 类别权重
    balance_index=0  # 背景类别的索引
)
```

---

## 七、测试命令示例

### MVTec-AD 多类别测试
```bash
python test_multi_defect.py \
    --dataset mvtec \
    --data_path ./data/mvtec \
    --save_path ./results/mvtec_multi_seg/zero_shot/ \
    --checkpoint_path ./exps/mvtec/epoch_2.pth \
    --config_path ./open_clip/model_configs/ViT-L-14-336.json \
    --model ViT-L-14-336 \
    --pretrained laion400m_e32 \
    --features_list 6 12 18 24 \
    --image_size 518
```

### VisA 多类别测试
```bash
python test_multi_defect.py \
    --dataset visa \
    --data_path ./data/visa \
    --save_path ./results/visa_multi_seg/zero_shot/ \
    --checkpoint_path ./exps/mvtec/epoch_2.pth \
    --config_path ./open_clip/model_configs/ViT-L-14-336.json \
    --model ViT-L-14-336 \
    --pretrained laion400m_e32 \
    --features_list 6 12 18 24 \
    --image_size 518
```

---

## 八、优势与局限

### 优势

1. **细粒度缺陷识别**: 能够区分不同的缺陷类型，而不仅仅是判断有无缺陷
2. **零样本泛化**: 利用 CLIP 的预训练知识，无需目标类别训练数据
3. **可解释性**: 通过文本提示提供语义级别的解释
4. **端到端训练**: 支持端到端的缺陷感知提示学习

### 局限

1. **依赖文本提示质量**: 手工设计的提示可能无法覆盖所有缺陷类型
2. **类别不平衡**: 某些缺陷类型样本很少，影响模型性能
3. **计算开销**: 需要为每个缺陷类型计算相似度，类别数量增加时计算量增大
4. **仅支持2D图像**: 无法直接处理3D点云数据（与PointAD互补）

---

## 九、与PointAD的潜在结合点

1. **3D多类型缺陷检测**: 将MultiADS的多类别框架扩展到3D点云
2. **多模态融合**: 结合PointAD的2D/3D融合与MultiADS的多类别分类
3. **提示学习**: 用PointAD的学习式提示替代MultiADS的手工提示
4. **评估方法**: 借鉴MultiADS的多类别评估指标到3D领域

---

## 十、总结

MultiADS 代表了异常检测领域从二元判断向细粒度分类的重要进步。其核心创新在于：

1. **任务定义**: 首个系统性研究多类型异常检测和分割的框架
2. **方法设计**: 通过缺陷感知的文本提示实现零样本多类别分类
3. **基准构建**: 为该任务建立了完整的评估基准和数据集支持

该方法为工业质检、医学影像等需要精确识别缺陷类型的应用场景提供了新的解决方案，也为后续研究指明了方向。

---

**参考文件**:
- `test_multi_defect.py` - 多类别测试主程序
- `dataset.py` - 数据加载（VisaDatasetV2支持多类别）
- `prompts/*.py` - 多类别文本提示生成
- `model.py` - LinearLayer特征映射
- `loss.py` - 多类别损失函数
- `train.py` - 训练脚本（包含多类别损失）
