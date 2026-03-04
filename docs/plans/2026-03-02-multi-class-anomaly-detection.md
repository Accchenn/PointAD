# Multi-Class Anomaly Detection Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Implement multi-class anomaly type classification in PointAD, adapted from MultiADS framework, for MVTec-3D AD dataset.

**Architecture:** Extend PointAD's binary anomaly detection (normal/abnormal) to multi-class classification that can identify specific defect types (e.g., crack, hole, contamination, etc.) for each 3D point. The approach combines MultiADS's defect-aware prompt learning with PointAD's 2D+3D hybrid representation.

**Tech Stack:** PyTorch 2.0, CLIP ViT-L/14@336px, MVTec-3D AD dataset, sklearn metrics

---

## Background Analysis

### Current PointAD Limitations
- Binary classification only (normal vs. abnormal)
- Outputs 2-channel similarity map (normal, abnormal)
- No differentiation between defect types

### MultiADS Approach (2D images)
- 21 defect types for MVTec-AD with per-class defect mapping
- Multi-class text prompts with ensemble learning
- Outputs C+1 channel probability map (good + C defect types)
- Per-defect AUROC, F1, AP metrics

### MVTec-3D AD Anomaly Types
```
bagel:       [good, contamination, crack, hole]
cookie:      [good, contamination, crack, hole]
cable_gland: [good, bent, cut, hole, thread]
carrot:      [good, contamination, crack, cut, hole]
dowel:       [good, bent, contamination, cut]
foam:        [good, color, contamination, cut]
peach:       [good, contamination, cut, hole]
potato:      [good, contamination, cut, hole]
rope:        [good, contamination, cut, open]
tire:        [good, contamination, cut, hole]
```

Total unique defect types: 9 (contamination, crack, hole, bent, cut, thread, color, open)

---

## Task 1: Create Defect Type Mapping Configuration

**Files:**
- Create: `configs/mvtec_3d_defect_types.py`

**Step 1: Create defect type mapping dictionary**

```python
# configs/mvtec_3d_defect_types.py

# MVTec-3D AD product to defect type mapping
product_type2defect_type_mvtec_3d = {
    'bagel': ['good', 'contamination', 'crack', 'hole'],
    'cookie': ['good', 'contamination', 'crack', 'hole'],
    'cable_gland': ['good', 'bent', 'cut', 'hole', 'thread'],
    'carrot': ['good', 'contamination', 'crack', 'cut', 'hole'],
    'dowel': ['good', 'bent', 'contamination', 'cut'],
    'foam': ['good', 'color', 'contamination', 'cut'],
    'peach': ['good', 'contamination', 'cut', 'hole'],
    'potato': ['good', 'contamination', 'cut', 'hole'],
    'rope': ['good', 'contamination', 'cut', 'open'],
    'tire': ['good', 'contamination', 'cut', 'hole'],
}

# All unique defect types across all products
all_defect_types = ['good', 'contamination', 'crack', 'hole',
                    'bent', 'cut', 'thread', 'color', 'open']

# Defect type to index mapping (for ground truth encoding)
defect_type_to_idx = {
    'good': 0,
    'contamination': 1,
    'crack': 2,
    'hole': 3,
    'bent': 4,
    'cut': 5,
    'thread': 6,
    'color': 7,
    'open': 8,
}

# Index to defect type mapping
idx_to_defect_type = {v: k for k, v in defect_type_to_idx.items()}
```

**Step 2: Verify the file was created correctly**

Run: `python -c "from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d; print(product_type2defect_type_mvtec_3d['bagel'])"`

Expected: `['good', 'combined', 'contamination', 'crack', 'hole']`

**Step 3: Commit**

```bash
git add configs/mvtec_3d_defect_types.py
git commit -m "feat: add MVTec-3D defect type mapping configuration"
```

---

## Task 2: Create Multi-Class Learnable Prompt Learner

**Key Change:** Unlike MultiADS which uses fixed prompt ensembles, PointAD uses **learnable prompts** (AnomalyCLIP_PromptLearner). We extend this approach to multi-class by learning separate context vectors for each defect type.

**Files:**
- Create: `prompts/prompt_learner_multi_class.py`

**Step 1: Create multi-class learnable prompt learner**

```python
# prompts/prompt_learner_multi_class.py

import os
from typing import Union, List
from pkg_resources import packaging
import torch
import numpy as np
from AnomalyCLIP_lib.simple_tokenizer import SimpleTokenizer as _Tokenizer
from copy import deepcopy
import torch.nn as nn

_tokenizer = _Tokenizer()


def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """Tokenize input texts."""
    if isinstance(texts, str):
        texts = [texts]
    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder[""]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)
    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)
    return result


def _get_clones(module, N):
    return nn.ModuleList([deepcopy(module) for i in range(N)])


class AnomalyCLIP_PromptLearner_MultiClass(nn.Module):
    """
    Multi-class learnable prompt learner for PointAD.

    Extends the binary AnomalyCLIP_PromptLearner to support multiple defect types.
    Each defect type has its own learnable context vectors optimized during training.
    """

    def __init__(self, clip_model, design_details, defect_types):
        """
        Args:
            clip_model: CLIP model
            design_details: dict with Prompt_length, learnabel_text_embedding_depth, learnabel_text_embedding_length
            defect_types: list of defect type names e.g. ['good', 'contamination', 'crack', 'hole']
        """
        super().__init__()

        self.defect_types = defect_types
        self.n_classes = len(defect_types)
        self.n_ctx = design_details["Prompt_length"]
        self.text_encoder_n_ctx = design_details["learnabel_text_embedding_length"]

        ctx_init = ""
        dtype = clip_model.transformer.get_cast_dtype()
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # Learnable context vectors for EACH defect type
        # Shape: (n_classes, n_ctx, ctx_dim)
        ctx_vectors = torch.empty(self.n_classes, self.n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)

        # Compound prompts for text encoder (same as original)
        self.compound_prompts_depth = design_details["learnabel_text_embedding_depth"]
        self.compound_prompts_text = nn.ParameterList([
            nn.Parameter(torch.empty(self.text_encoder_n_ctx, ctx_dim))
            for _ in range(self.compound_prompts_depth - 1)
        ])
        for single_para in self.compound_prompts_text:
            nn.init.normal_(single_para, std=0.02)

        single_layer = nn.Linear(ctx_dim, 896)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        # Tokenize class names
        classnames = [name.replace("_", " ") for name in defect_types]
        prompts = []
        for classname in classnames:
            prompts.append(" ".join(["X"] * self.n_ctx) + " " + classname + ".")

        tokenized_prompts = []
        for p in prompts:
            tokenized_prompts.append(tokenize(p))
        tokenized_prompts = torch.cat(tokenized_prompts)

        # Get fixed token embeddings
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # CLS token
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:, :])
        self.register_buffer("tokenized_prompts", tokenized_prompts)

        print(f"MultiClass PromptLearner: {self.n_classes} classes, defects: {defect_types}")

    def forward(self, cls_id=None):
        """
        Generate learnable prompts for all defect types.

        Returns:
            prompts: (n_classes, seq_len, ctx_dim)
            tokenized_prompts: corresponding tokens
            compound_prompts_text: for text encoder
        """
        ctx = self.ctx  # (n_classes, n_ctx, ctx_dim)
        prefix = self.token_prefix  # (n_classes, 1, ctx_dim)
        suffix = self.token_suffix  # (n_classes, *, ctx_dim)

        # Concatenate: [CLS] + [learnable_ctx] + [classname] + [.]
        prompts = torch.cat([prefix, ctx, suffix], dim=1)

        return prompts, self.tokenized_prompts, self.compound_prompts_text


# Factory function
from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d


def create_multi_class_prompt_learner(clip_model, design_details, class_name):
    """Create prompt learner for specific product class."""
    defect_types = product_type2defect_type_mvtec_3d.get(class_name, ['good'])
    return AnomalyCLIP_PromptLearner_MultiClass(clip_model, design_details, defect_types)
```

**Step 2: Verify the module imports correctly**

Run: `python -c "from prompts.prompt_learner_multi_class import AnomalyCLIP_PromptLearner_MultiClass; print('Import successful')"`

Expected: `Import successful`

**Step 3: Commit**

```bash
git add prompts/prompt_learner_multi_class.py
git commit -m "feat: add multi-class learnable prompt learner"
```


---

## Task 3: Update Dataset for Multi-Class Labels

**Files:**
- Modify: `dataset.py:175-256` (Dataset.__getitem__ method)
- Modify: `generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_whole.py:33-76` (MVTecSolver.run method)

**Step 1: Update dataset JSON generation to include defect type**

```python
# In generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_whole.py

# Add defect_type field to each info entry
for idx, d2_img_name in enumerate(d2_img_names):
    info_img = dict(
        d2_img_path=f'{img_path}/rgb/{d2_img_name}',
        d2_mask_path=f'{img_path}/gt/{d2_mask_names[idx]}' if d2_mask_names else '',
        d3_pc=f'{img_path}/xyz/{d3_pc[idx]}',
        cls_name=cls_name,
        specie_name=specie,  # This is the defect type folder name
        anomaly=1 if is_abnormal else 0,
        defect_type=specie if is_abnormal else 'good',  # NEW: explicit defect type
        d2_render_img_path=f'{img_path}/2d_rendering/{d2_img_name.split(".")[0]}',
        d2_render_gt_path=f'{img_path}/2d_gt/{d2_img_name.split(".")[0]}',
        d2_corrdinate=f'{img_path}/2d_3d_cor/{d2_img_name.split(".")[0]}',
    )
    cls_info.append(info_img)
```

**Step 2: Update dataset.py to load defect_type**

```python
# In dataset.py, modify __getitem__ method around line 176

def __getitem__(self, index):
    data = self.data_all[index]

    if self.dataset_name == 'mvtec_pc_3d_rgb' or self.dataset_name == "mvtec" or self.dataset_name == 'eye_pc_3d_rgb':
        img_path, mask_path, cls_name, specie_name, anomaly = data['d2_img_path'], data['d2_mask_path'], data['cls_name'], \
                                                                    data['specie_name'], data['anomaly']
        # NEW: Load defect_type from metadata, default to specie_name if not present
        defect_type = data.get('defect_type', specie_name)
        d2_render_img_path, d2_render_gt_path, d2_corrdinate_path = data['d2_render_img_path'], data['d2_render_gt_path'], data['d2_corrdinate']

    # ... (rest of the loading code remains the same)

    # NEW: Include defect_type in the return dictionary
    return {
        'img': img,
        'img_mask': img_mask,
        'cls_name': cls_name,
        'anomaly': anomaly,
        'defect_type': defect_type,  # NEW: defect type for multi-class learning
        'd2_render_img': d2_render_img,
        'd2_render_anomaly': rendering_anomaly,
        'd2_render_gt': d2_render_gt,
        'd2_3d_cor': d2_3d_cor,
        'img_path': os.path.join(self.root, img_path),
        "cls_id": self.class_name_map_class_id[cls_name],
        "d2_render_img_path": d2_render_img_path,
        "non_zero_index": non_zero_index_arr,
        "index": torch.LongTensor([index])
    }
```

**Step 3: Regenerate dataset JSON with defect_type**

Run: `python generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_whole.py`

Expected: New `all_meta.json` with `defect_type` field for each sample

**Step 4: Verify the updated dataset loads correctly**

Run: `python -c "
from dataset import Dataset
from utils import get_transform
import argparse

args = argparse.Namespace(image_size=336, point_size=336)
preprocess, target_transform, target_transform_pc = get_transform(args)
data = Dataset(root='data/mvtec_3d_anomaly_detection', transform=preprocess,
               target_transform=target_transform, target_transform_pc=target_transform_pc,
               dataset_name='mvtec', point_size=336, is_all=True, mode='test')
sample = data[0]
print('defect_type:', sample['defect_type'])
"`

Expected: `defect_type: good` or `defect_type: crack` etc.

**Step 5: Commit**

```bash
git add dataset.py generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_whole.py
git commit -m "feat: add defect_type field to dataset for multi-class classification"
```

---

## Task 4: Create Multi-Class Training Script

**Files:**
- Create: `train_multi_class.py`

**Step 1: Create multi-class training script**

```python
# train_multi_class.py

import AnomalyCLIP_lib
import torch
import argparse
import torch.nn.functional as F
from prompts.prompt_learner_multi_class import AnomalyCLIP_PromptLearner_MultiClass, create_multi_class_prompt_learner
from loss import FocalLoss, BinaryDiceLoss
from utils import normalize, get_transform
from dataset import Dataset
from logger import get_logger
from tqdm import tqdm
import numpy as np
import os
import random

from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d, defect_type_to_idx


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def back_to_3d_multi_class(d2_similarity_map, d2_3d_cor, non_zero_index, num_classes, ori_resolution=336):
    """
    Back-project 2D multi-class similarity map to 3D.

    Args:
        d2_similarity_map: (B*nv, H*W, num_classes) similarity map
        d2_3d_cor: (B, nv, num_points, 3) correspondence
        non_zero_index: (B, 1, num_points, 1) valid point mask
        num_classes: number of defect classes
        ori_resolution: original image resolution

    Returns:
        point_logits: (B, num_classes, h, w) 3D point logits
    """
    h = torch.sqrt(torch.tensor(d2_3d_cor.shape[2])).int()
    w = h
    b, nv, num_points, _ = d2_3d_cor.shape
    xx = d2_3d_cor[:, :, :, 0].reshape(-1).long()
    yy = d2_3d_cor[:, :, :, 1].reshape(-1).long()
    nbatch = torch.repeat_interleave(torch.arange(0, b*nv)[:, None], num_points).reshape(-1, ).cuda().long()

    # d2_similarity_map: (B*nv, num_classes, H, W) after permute
    d2_similarity_map = d2_similarity_map.permute(0, 2, 1)  # (B*nv, H*W, num_classes)

    point_logits = d2_similarity_map[nbatch, :, yy, xx]  # (B*nv*num_points, num_classes)
    point_logits = point_logits.reshape(b, nv, num_points, num_classes)

    vweights = torch.ones((1, nv, 1, 1))
    vweights = vweights.reshape(1, -1, 1, 1).to(point_logits.device)
    is_seen = d2_3d_cor[:, :, :, 2].reshape(b, nv, num_points, 1)
    point_logits = point_logits * vweights * is_seen * non_zero_index

    mask = is_seen.bool() | (~non_zero_index.bool())
    point_logits = point_logits.sum(1) / (mask.sum(1).clamp(min=1))
    point_logits = point_logits.reshape(b, num_classes, h, w)

    return point_logits


def train(args):
    logger = get_logger(args.save_path)
    preprocess, target_transform, target_transform_pc = get_transform(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    AnomalyCLIP_parameters = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx
    }

    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=AnomalyCLIP_parameters)
    model.eval()

    train_data = Dataset(
        root=args.train_data_path,
        transform=preprocess,
        target_transform=target_transform,
        target_transform_pc=target_transform_pc,
        dataset_name=args.dataset,
        train_dataset_name=args.train_dataset_name,
        point_size=args.point_size
    )
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

    # Multi-class learnable prompt learner
    # Each defect type gets its own learnable context vectors
    prompt_learner = create_multi_class_prompt_learner(
        model.to("cpu"),
        AnomalyCLIP_parameters,
        args.train_dataset_name  # e.g., 'bagel' -> ['good', 'contamination', 'crack', 'hole']
    )
    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=20)

    if args.finetune_from:
        if os.path.isfile(args.finetune_from):
            checkpoint = torch.load(args.finetune_from, map_location=device)
            if "prompt_learner" in checkpoint:
                prompt_learner.load_state_dict(checkpoint["prompt_learner"])
                print(f"Loaded prompt_learner from {args.finetune_from}")

    optimizer = torch.optim.Adam(list(prompt_learner.parameters()), lr=args.learning_rate, betas=(0.5, 0.999))

    # Multi-class loss
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    model.eval()
    prompt_learner.train()

    for epoch in tqdm(range(args.epoch)):
        model.eval()
        prompt_learner.train()
        d2_pixel_loss_list = []
        d3_global_loss_list = []
        d3_point_loss_list = []
        d2_image_loss_list = []

        for items in tqdm(train_dataloader):
            label = items['anomaly']
            defect_type = items['defect_type']  # NEW: defect type for each sample
            cls_name = items['cls_name']

            render_image = items['d2_render_img'].to(device)
            b, nv, c, h, w = render_image.shape
            render_image = render_image.reshape(-1, c, h, w)

            d2_render_anomaly = items['d2_render_anomaly'].to(device)
            d2_3d_cor = items['d2_3d_cor'].to(device)
            non_zero_index = items['non_zero_index'].to(device)
            non_zero_index = non_zero_index.unsqueeze(1).repeat(1, nv, 1, 1)

            gt = items['img_mask'].squeeze().to(device)
            gt[gt > 0.5] = 1
            gt[gt <= 0.5] = 0

            # NEW: Convert to multi-class ground truth
            num_classes = len(product_type2defect_type_mvtec_3d[cls_name[0]])
            gt_multi_class = torch.zeros(b, h, w, device=device, dtype=torch.long)
            for i in range(b):
                defect_idx = product_type2defect_type_mvtec_3d[cls_name[i]].index(defect_type[i])
                gt_multi_class[i] = defect_idx * gt[i]  # 0 for background, defect_idx for defect pixels

            render_gt_mask = items['d2_render_gt'].to(device)
            render_gt_mask[render_gt_mask > 0.5], render_gt_mask[render_gt_mask <= 0.5] = 1, 0
            render_gt_mask = render_gt_mask.reshape(-1, 1, h, w)

            with torch.no_grad():
                image_features, patch_features = model.encode_image(
                    render_image, args.features_list, DPAM_layer=20, pruning_config=None
                )
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Get learnable prompts for multi-class
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)
            text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
            # text_features shape: (n_classes, seq_len, ctx_dim) -> need to encode to get embeddings

            # Encode prompts to get text feature embeddings for each defect type
            text_features_encoded = []
            for i in range(text_features.shape[0]):  # For each defect type
                # Each prompt needs to be encoded separately
                single_prompt = text_features[i:i+1]  # (1, seq_len, ctx_dim)
                # Encode through transformer to get feature
                encoded = model.encode_text_learn(single_prompt, tokenized_prompts[i:i+1], compound_prompts_text)
                text_features_encoded.append(encoded)

            # Stack: (n_classes, embedding_dim)
            text_features_stacked = torch.stack(text_features_encoded).squeeze(1)  # (n_classes, embed_dim)
            text_features_stacked = text_features_stacked / text_features_stacked.norm(dim=-1, keepdim=True)

            # Image-level prediction: compute similarity with all defect type features
            text_probs = ((image_features @ text_features_stacked.T) * 100.).softmax(dim=-1)
            # Binary: good vs any defect
            abnormal_prob = text_probs[:, 1:].sum(dim=-1)  # Sum all abnormal class probs
            d2_image_loss = F.binary_cross_entropy(
                abnormal_prob,
                d2_render_anomaly.reshape(-1).float().cuda()
            )

            # Global 3D loss (binary)
            text_probs_3d = text_probs.mean(dim=0)  # Average over views
            d3_global_loss = F.binary_cross_entropy(
                text_probs_3d[1:].sum(),
                label.float().cuda()
            )

            # Multi-class pixel-level loss
            patch_feature = patch_features[0]
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

            # Compute similarity with each defect type's text features
            # text_features_stacked: (n_classes, embed_dim)
            # patch_feature: (B*nv, num_tokens, embed_dim)

            # Reshape patch tokens: (B*nv, num_tokens, embed_dim)
            # Compute similarity: (B*nv, num_tokens, n_classes)
            similarity = torch.bmm(patch_feature, text_features_stacked.T.unsqueeze(0).expand(patch_feature.shape[0], -1, -1))

            # Get similarity map: (B*nv, n_classes, H, W)
            similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity, args.image_size)
            similarity_map = similarity_map.permute(0, 3, 1, 2)  # (B*nv, num_classes, H, W)

            # 2D pixel loss (multi-class)
            d2_pixel_loss = F.cross_entropy(
                similarity_map,
                render_gt_mask.squeeze().long().repeat(nv)
            )

            # Back-project to 3D
            d3_similarity_map = back_to_3d_multi_class(
                similarity_map, d2_3d_cor, non_zero_index, num_classes
            )

            # 3D point loss (multi-class)
            d3_point_loss = F.cross_entropy(d3_similarity_map, gt_multi_class)

            optimizer.zero_grad()
            (d3_point_loss + d2_pixel_loss + d3_global_loss + d2_image_loss).backward()
            optimizer.step()

            d2_pixel_loss_list.append(d2_pixel_loss.item())
            d3_point_loss_list.append(d3_point_loss.item())
            d3_global_loss_list.append(d3_global_loss.item())
            d2_image_loss_list.append(d2_image_loss.item())

        if (epoch + 1) % args.print_freq == 0:
            logger.info(
                'epoch [{}/{}], d2_pixel_loss:{:.4f}, d3_point_loss:{:.4f}, '
                'd3_global_loss:{:.4f}, d2_image_loss:{:.4f}'.format(
                    epoch + 1, args.epoch,
                    np.mean(d2_pixel_loss_list),
                    np.mean(d3_point_loss_list),
                    np.mean(d3_global_loss_list),
                    np.mean(d2_image_loss_list)
                )
            )

        if (epoch + 1) % args.save_freq == 0:
            ckp_path = os.path.join(args.save_path, 'epoch_' + str(epoch + 1) + '.pth')
            torch.save({"prompt_learner": prompt_learner.state_dict()}, ckp_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("PointAD-MultiClass", add_help=True)
    parser.add_argument("--train_data_path", type=str, default="./data/mvtec_3d_anomaly_detection")
    parser.add_argument("--save_path", type=str, default='./checkpoint_multi_class')
    parser.add_argument("--dataset", type=str, default='mvtec')
    parser.add_argument("--train_dataset_name", type=str, default='bagel')
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--epoch", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=336)
    parser.add_argument("--point_size", type=int, default=336)
    parser.add_argument("--print_freq", type=int, default=1)
    parser.add_argument("--save_freq", type=int, default=1)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--finetune_from", type=str, default=None)

    args = parser.parse_args()
    setup_seed(args.seed)
    train(args)
```

**Step 2: Verify script imports correctly**

Run: `python -m py_compile train_multi_class.py`

Expected: No errors

**Step 3: Commit**

```bash
git add train_multi_class.py
git commit -m "feat: add multi-class training script for MVTec-3D"
```

---

## Task 5: Create Multi-Class Testing Script

**Files:**
- Create: `test_multi_class.py`

**Step 1: Create multi-class testing script**

```python
# test_multi_class.py

import AnomalyCLIP_lib
import torch
import argparse
import time
import torch.nn.functional as F
from prompts.prompt_learner_multi_class import AnomalyCLIP_PromptLearner_MultiClass, create_multi_class_prompt_learner
from loss import FocalLoss, BinaryDiceLoss
from utils import normalize, get_transform
from dataset import Dataset
from logger import get_logger
from tqdm import tqdm
import numpy as np
import os
import random
from tabulate import tabulate
from visualization import visualizer
from metrics import image_level_metrics, pixel_level_metrics
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import label_binarize

from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def back_to_3d_multi_class(d2_similarity_map, d2_3d_cor, non_zero_index, num_classes, ori_resolution=336):
    """Back-project 2D multi-class similarity map to 3D."""
    h = torch.sqrt(torch.tensor(d2_3d_cor.shape[2])).int()
    w = h
    b, nv, num_points, _ = d2_3d_cor.shape
    xx = d2_3d_cor[:, :, :, 0].reshape(-1).long()
    yy = d2_3d_cor[:, :, :, 1].reshape(-1).long()
    nbatch = torch.repeat_interleave(torch.arange(0, b*nv)[:, None], num_points).reshape(-1, ).cuda().long()

    d2_similarity_map = d2_similarity_map.permute(0, 2, 1)
    point_logits = d2_similarity_map[nbatch, :, yy, xx]
    point_logits = point_logits.reshape(b, nv, num_points, num_classes)

    vweights = torch.ones((1, nv, 1, 1))
    vweights = vweights.reshape(1, -1, 1, 1).to(point_logits.device)
    is_seen = d2_3d_cor[:, :, :, 2].reshape(b, nv, num_points, 1)
    point_logits = point_logits * vweights * is_seen * non_zero_index

    mask = is_seen.bool() | (~non_zero_index.bool())
    point_logits = point_logits.sum(1) / (mask.sum(1).clamp(min=1))
    point_logits = point_logits.reshape(b, num_classes, h, w)

    return point_logits


def test(args):
    img_size = args.image_size
    features_list = args.features_list
    dataset_dir = args.data_path
    save_path = args.save_path
    dataset_name = args.dataset
    train_class = args.train_class

    logger = get_logger(args.save_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    AnomalyCLIP_parameters = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx
    }

    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=AnomalyCLIP_parameters)
    model.eval()

    preprocess, target_transform, target_transform_pc = get_transform(args)
    test_data = Dataset(
        root=dataset_dir,
        dataset_name=dataset_name,
        transform=preprocess,
        target_transform=target_transform,
        target_transform_pc=target_transform_pc,
        mode='test',
        is_all=True,
        point_size=args.point_size
    )

    if args.test_class is not None:
        test_data.data_all = [d for d in test_data.data_all if d.get("cls_name") == args.test_class]
        test_data.length = len(test_data.data_all)
        test_data.cls_names = [args.test_class]

    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    obj_list = [args.test_class] if args.test_class is not None else test_data.obj_list

    # Initialize results storage
    results = {}
    for obj in obj_list:
        results[obj] = {
            'gt_sp': [],
            'pr_sp': [],
            'imgs_masks': [],
            'anomaly_maps': [],  # Binary anomaly maps
            'class_maps': [],    # Multi-class prediction maps
            'gt_class_maps': []  # Multi-class ground truth maps
        }

    if args.test_class is None:
        obj_list = [c for c in obj_list if c != train_class]

    from prompt_ensemble import AnomalyCLIP_PromptLearner
    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), AnomalyCLIP_parameters)
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
    prompt_learner.load_state_dict(checkpoint["prompt_learner"])
    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=args.dpam_layer)

    model.to(device)

    for items in tqdm(test_dataloader):
        image = items['img'].to(device)
        cls_name = items['cls_name'][0]
        defect_type = items['defect_type'][0]
        gt_mask = items['img_mask']
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

        # Create multi-class ground truth
        num_classes = len(product_type2defect_type_mvtec_3d[cls_name])
        defect_idx = product_type2defect_type_mvtec_3d[cls_name].index(defect_type)
        gt_class_map = torch.zeros_like(gt_mask)
        gt_class_map[gt_mask > 0] = defect_idx

        results[cls_name]['imgs_masks'].append(gt_mask)
        results[cls_name]['gt_class_maps'].append(gt_class_map.squeeze(0))
        results[cls_name]['gt_sp'].append(items['anomaly'].item())

        render_image = items['d2_render_img'].to(device)
        b, nv, c, h, w = render_image.shape
        render_image = render_image.reshape(-1, c, h, w)
        d2_3d_cor = items['d2_3d_cor'].to(device)
        non_zero_index = items['non_zero_index'].to(device)
        non_zero_index = non_zero_index.unsqueeze(1).repeat(1, nv, 1, 1)

        with torch.no_grad():
            image_features, patch_features = model.visual(
                render_image.type(model.dtype),
                features_list,
                DPAM_layer=20,
                pruning_config=None
            )

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Get multi-class text features
            multi_class_text_features = encode_text_with_prompt_ensemble_mvtec_3d(
                model, [cls_name], lambda x: tokenize(x), device
            )[cls_name]

            # Image-level prediction (binary: normal vs abnormal)
            # Use sum of all abnormal classes
            text_probs = ((image_features @ multi_class_text_features.T) * 100.).softmax(dim=-1)
            abnormal_prob = text_probs[:, 1:].sum(dim=-1)  # Sum all abnormal classes
            results[cls_name]['pr_sp'].append(abnormal_prob.max().cpu().item())

            # Pixel-level prediction (multi-class)
            patch_feature = patch_features[0]
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

            similarity, _ = AnomalyCLIP_lib.compute_similarity(patch_feature, multi_class_text_features.T)
            similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], args.image_size)
            similarity_map = similarity_map.permute(0, 3, 1, 2)

            # 3D back-projection
            d3_similarity_map = back_to_3d_multi_class(
                similarity_map, d2_3d_cor, non_zero_index, num_classes
            )

            # Apply softmax to get class probabilities
            class_prob_map = F.softmax(d3_similarity_map, dim=1)  # (1, num_classes, H, W)

            # Binary anomaly map (sum of all abnormal classes)
            anomaly_map = class_prob_map[:, 1:, :, :].sum(dim=1)  # (1, H, W)
            anomaly_map = torch.stack([
                torch.from_numpy(gaussian_filter(i, sigma=args.sigma))
                for i in anomaly_map.detach().cpu()
            ], dim=0)

            # Class prediction map (argmax)
            class_map = class_prob_map.argmax(dim=1).squeeze(0)  # (H, W)

            results[cls_name]['anomaly_maps'].append(anomaly_map)
            results[cls_name]['class_maps'].append(class_map.cpu())

    # Compute metrics
    compute_multi_class_metrics(results, obj_list, logger, product_type2defect_type_mvtec_3d)


def compute_multi_class_metrics(results, obj_list, logger, defect_mapping):
    """Compute multi-class metrics including per-class AUROC, F1, AP."""

    # Overall metrics
    table_ls = []
    image_auroc_list = []
    pixel_auroc_list = []
    pixel_aupro_list = []

    # Per-defect-type metrics
    defect_auroc = {}
    defect_f1 = {}
    defect_ap = {}

    for obj in obj_list:
        table = [obj]
        num_classes = len(defect_mapping[obj])

        # Gather predictions and ground truths
        gt_px = np.concatenate([r.squeeze().numpy() for r in results[obj]['imgs_masks']])
        pr_px = np.concatenate([r.squeeze().numpy() for r in results[obj]['anomaly_maps']])

        gt_sp = np.array(results[obj]['gt_sp'])
        pr_sp = np.array(results[obj]['pr_sp'])

        # Image-level metrics
        image_auroc = roc_auc_score(gt_sp, pr_sp) if len(np.unique(gt_sp)) > 1 else 1.0
        image_auroc_list.append(image_auroc)

        # Pixel-level metrics
        pixel_auroc = roc_auc_score(gt_px.ravel(), pr_px.ravel()) if gt_px.sum() > 0 else 1.0
        pixel_auroc_list.append(pixel_auroc)

        # Multi-class metrics
        gt_class = np.concatenate([r.numpy().ravel() for r in results[obj]['gt_class_maps']])
        pr_class = np.concatenate([
            F.one_hot(r.long(), num_classes).numpy().reshape(-1, num_classes)
            for r in results[obj]['class_maps']
        ])

        # Filter out background pixels for defect-specific metrics
        defect_mask = gt_class > 0
        if defect_mask.sum() > 0:
            gt_class_defect = gt_class[defect_mask]
            pr_class_defect = pr_class[defect_mask]

            for class_idx, defect_name in enumerate(defect_mapping[obj]):
                if class_idx == 0:  # Skip 'good' class
                    continue

                class_mask = gt_class_defect == class_idx
                if class_mask.sum() > 0:
                    # AUROC for this defect type (one-vs-rest)
                    gt_binary = (gt_class_defect == class_idx).astype(int)
                    pr_binary = pr_class_defect[:, class_idx]

                    try:
                        class_auroc = roc_auc_score(gt_binary, pr_binary)
                        class_f1 = f1_score(gt_binary, (pr_binary > 0.5).astype(int))
                        class_ap = average_precision_score(gt_binary, pr_binary)

                        if defect_name not in defect_auroc:
                            defect_auroc[defect_name] = []
                            defect_f1[defect_name] = []
                            defect_ap[defect_name] = []

                        defect_auroc[defect_name].append(class_auroc)
                        defect_f1[defect_name].append(class_f1)
                        defect_ap[defect_name].append(class_ap)
                    except:
                        pass

        table.append(str(np.round(image_auroc * 100, 1)))
        table.append(str(np.round(pixel_auroc * 100, 1)))
        table_ls.append(table)

    # Summary table
    table_ls.append(['mean',
                    str(np.round(np.mean(image_auroc_list) * 100, 1)),
                    str(np.round(np.mean(pixel_auroc_list) * 100, 1))])

    logger.info("\n=== Overall Metrics ===")
    logger.info("\n%s", tabulate(table_ls, headers=['objects', 'image_auroc', 'pixel_auroc'], tablefmt="pipe"))

    # Per-defect-type summary
    defect_table = []
    for defect in sorted(defect_auroc.keys()):
        defect_table.append([
            defect,
            str(np.round(np.mean(defect_auroc[defect]) * 100, 1)),
            str(np.round(np.mean(defect_f1[defect]) * 100, 1)),
            str(np.round(np.mean(defect_ap[defect]) * 100, 1))
        ])

    if defect_table:
        logger.info("\n=== Per-Defect-Type Metrics ===")
        logger.info("\n%s", tabulate(defect_table, headers=['defect', 'auroc', 'f1', 'ap'], tablefmt="pipe"))


def tokenize(texts):
    """Simple tokenizer for multi-class prompts."""
    from prompts.prompt_ensemble import tokenize
    return tokenize(texts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("PointAD-MultiClass-Test", add_help=True)
    parser.add_argument("--data_path", type=str, default="./data/mvtec_3d_anomaly_detection")
    parser.add_argument("--save_path", type=str, default='./results_multi_class/')
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint_multi_class/epoch_15.pth')
    parser.add_argument("--dataset", type=str, default='mvtec')
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--image_size", type=int, default=336)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--metrics", type=str, default='image-pixel-level')
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--sigma", type=int, default=4)
    parser.add_argument("--train_class", type=str, default="bagel")
    parser.add_argument("--test_class", type=str, default=None)
    parser.add_argument("--point_size", type=int, default=336)
    parser.add_argument("--dpam_layer", type=int, default=20)

    args = parser.parse_args()
    setup_seed(args.seed)
    test(args)
```

**Step 2: Verify script syntax**

Run: `python -m py_compile test_multi_class.py`

Expected: No errors

**Step 3: Commit**

```bash
git add test_multi_class.py
git commit -m "feat: add multi-class testing script for MVTec-3D"
```

---

## Task 6: Create Training and Testing Shell Scripts

**Files:**
- Create: `train_multi_class.sh`
- Create: `test_multi_class.sh`

**Step 1: Create training shell script**

```bash
#!/bin/bash

# train_multi_class.sh
# Multi-class anomaly detection training for MVTec-3D AD

device=0
dataset="mvtec"
train_data_path="./data/mvtec_3d_anomaly_detection"
save_path="./checkpoint_multi_class/${dataset}_bagel"
train_dataset_name="bagel"

CUDA_VISIBLE_DEVICES=$device python train_multi_class.py \
    --train_data_path ${train_data_path} \
    --save_path ${save_path} \
    --dataset ${dataset} \
    --train_dataset_name ${train_dataset_name} \
    --depth 9 \
    --n_ctx 12 \
    --t_n_ctx 4 \
    --features_list 6 12 18 24 \
    --epoch 15 \
    --learning_rate 0.001 \
    --batch_size 4 \
    --image_size 336 \
    --point_size 336 \
    --print_freq 1 \
    --save_freq 5 \
    --seed 111
```

**Step 2: Create testing shell script**

```bash
#!/bin/bash

# test_multi_class.sh
# Multi-class anomaly detection testing for MVTec-3D AD

device=0
dataset="mvtec"
data_path="./data/mvtec_3d_anomaly_detection"
checkpoint_path="./checkpoint_multi_class/${dataset}_bagel/epoch_15.pth"
save_path="./results_multi_class/${dataset}_bagel"
train_class="bagel"

CUDA_VISIBLE_DEVICES=$device python test_multi_class.py \
    --data_path ${data_path} \
    --save_path ${save_path} \
    --checkpoint_path ${checkpoint_path} \
    --dataset ${dataset} \
    --features_list 6 12 18 24 \
    --image_size 336 \
    --depth 9 \
    --n_ctx 12 \
    --t_n_ctx 4 \
    --sigma 4 \
    --train_class ${train_class} \
    --test_class null \
    --point_size 336 \
    --dpam_layer 20 \
    --seed 111
```

**Step 3: Make scripts executable**

Run: `chmod +x train_multi_class.sh test_multi_class.sh`

Expected: Scripts become executable

**Step 4: Commit**

```bash
git add train_multi_class.sh test_multi_class.sh
git commit -m "feat: add training and testing shell scripts for multi-class"
```

---

## Task 7: Update metrics.py for Multi-Class Evaluation

**Files:**
- Modify: `metrics.py` (add multi-class metric functions)

**Step 1: Add multi-class metric functions**

```python
# Add to metrics.py

def multi_class_pixel_level_metrics(results, obj, defect_mapping):
    """
    Compute pixel-level metrics for multi-class anomaly detection.

    Args:
        results: results dictionary containing predictions and ground truths
        obj: object class name
        defect_mapping: dict mapping class names to defect types

    Returns:
        dict with per-defect metrics
    """
    from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
    import numpy as np

    gt_class_maps = results[obj].get('gt_class_maps', [])
    class_maps = results[obj].get('class_maps', [])
    num_classes = len(defect_mapping[obj])

    if len(gt_class_maps) == 0 or len(class_maps) == 0:
        return {}

    # Concatenate all samples
    gt_flat = np.concatenate([m.numpy().ravel() for m in gt_class_maps])
    pr_flat = np.concatenate([
        F.one_hot(m.long(), num_classes).numpy().reshape(-1, num_classes)
        for m in class_maps
    ])

    metrics_dict = {}

    # Compute metrics for each defect type
    for class_idx, defect_name in enumerate(defect_mapping[obj]):
        if class_idx == 0:  # Skip 'good' class for defect-specific metrics
            continue

        # One-vs-rest binary classification
        gt_binary = (gt_flat == class_idx).astype(int)
        pr_binary = pr_flat[:, class_idx]

        # Skip if no positive samples
        if gt_binary.sum() == 0:
            continue

        try:
            auroc = roc_auc_score(gt_binary, pr_binary)
            f1 = f1_score(gt_binary, (pr_binary > 0.5).astype(int), zero_division=0)
            ap = average_precision_score(gt_binary, pr_binary)

            metrics_dict[defect_name] = {
                'auroc': auroc,
                'f1': f1,
                'ap': ap
            }
        except Exception as e:
            print(f"Error computing metrics for {defect_name}: {e}")

    return metrics_dict


def compute_mean_class_metrics(all_metrics):
    """
    Compute mean metrics across all classes for each defect type.

    Args:
        all_metrics: dict mapping class names to their metrics

    Returns:
        dict with aggregated metrics per defect type
    """
    defect_metrics = {}

    for cls_name, cls_metrics in all_metrics.items():
        for defect_name, metrics in cls_metrics.items():
            if defect_name not in defect_metrics:
                defect_metrics[defect_name] = {'auroc': [], 'f1': [], 'ap': []}

            defect_metrics[defect_name]['auroc'].append(metrics['auroc'])
            defect_metrics[defect_name]['f1'].append(metrics['f1'])
            defect_metrics[defect_name]['ap'].append(metrics['ap'])

    # Compute mean for each defect type
    mean_metrics = {}
    for defect_name, values in defect_metrics.items():
        mean_metrics[defect_name] = {
            'auroc': np.mean(values['auroc']) if values['auroc'] else 0,
            'f1': np.mean(values['f1']) if values['f1'] else 0,
            'ap': np.mean(values['ap']) if values['ap'] else 0
        }

    return mean_metrics
```

**Step 2: Verify metrics.py syntax**

Run: `python -m py_compile metrics.py`

Expected: No errors

**Step 3: Commit**

```bash
git add metrics.py
git commit -m "feat: add multi-class metrics to metrics.py"
```

---

## Task 8: Regenerate Dataset JSON with Defect Types

**Step 1: Run the updated dataset generation script**

Run: `python generate_dataset_json/mvtec_3d_anomaly_mvtect_3d_ad_whole.py`

Expected: Updates `data/mvtec_3d_anomaly_detection/all_meta.json` with `defect_type` field

**Step 2: Verify the JSON structure**

Run: `python -c "
import json
with open('data/mvtec_3d_anomaly_detection/all_meta.json', 'r') as f:
    data = json.load(f)
# Check first test sample
sample = data['test']['bagel'][0]
print('Sample keys:', sample.keys())
print('defect_type:', sample.get('defect_type', 'NOT FOUND'))
print('specie_name:', sample.get('specie_name'))
"`

Expected output:
```
Sample keys: dict_keys(['d2_img_path', 'd2_mask_path', 'd3_pc', 'cls_name', 'specie_name', 'anomaly', 'd2_render_img_path', 'd2_render_gt_path', 'd2_corrdinate', 'defect_type'])
defect_type: good
specie_name: good
```

**Step 3: No commit needed** (data files not tracked)

---

## Task 9: Create Documentation

**Files:**
- Create: `docs/MULTI_CLASS_DETECTION.md`

**Step 1: Create comprehensive documentation**

```markdown
# Multi-Class Anomaly Detection in PointAD

## Overview

This extension adds multi-class anomaly type classification to PointAD, following the MultiADS framework approach adapted for 3D point cloud data.

## Architecture

### Key Differences from Binary Detection

| Aspect | Binary PointAD | Multi-Class PointAD |
|--------|----------------|---------------------|
| Output | 2 channels (normal, abnormal) | C channels (good + C-1 defect types) |
| Text Prompts | Normal/Abnormal | Per-defect prompts |
| Loss | Binary cross-entropy | Categorical cross-entropy |
| Metrics | AUROC, AUPRO | Per-defect AUROC, F1, AP |

### MVTec-3D AD Defect Types

| Class | Defect Types |
|-------|--------------|
| bagel | good, contamination, crack, hole |
| cookie | good, contamination, crack, hole |
| cable_gland | good, bent, cut, hole, thread |
| carrot | good, contamination, crack, cut, hole |
| dowel | good, bent, contamination, cut |
| foam | good, color, contamination, cut |
| peach | good, contamination, cut, hole |
| potato | good, contamination, cut, hole |
| rope | good, contamination, cut, open |
| tire | good, contamination, cut, hole |

## Usage

### Training

```bash
bash train_multi_class.sh
```

### Testing

```bash
bash test_multi_class.sh
```

### Output Format

The model outputs:
- **Binary anomaly map**: Probability of any defect
- **Multi-class map**: Per-pixel defect type classification
- **Per-defect metrics**: AUROC, F1, AP for each defect type

## Implementation Details

### Files Modified

- `configs/mvtec_3d_defect_types.py`: Defect type mappings
- `prompts/prompt_learner_multi_class.py`: Multi-class **learnable** prompt learner (key difference from MultiADS)
- `dataset.py`: Added `defect_type` field loading
- `train_multi_class.py`: Multi-class training script
- `test_multi_class.py`: Multi-class testing script
- `metrics.py`: Multi-class metrics

### Key Difference from MultiADS

**MultiADS** uses fixed prompt ensembles with hand-crafted templates.

**PointAD** (this implementation) uses **learnable prompt context vectors** optimized during training:
- Each defect type has its own set of learnable context vectors
- During training: prompts are optimized via backpropagation
- During testing: learned prompts encode defect-specific knowledge

### Key Functions

- `AnomalyCLIP_PromptLearner_MultiClass`: Learnable prompt learner for multiple defect types
- `create_multi_class_prompt_learner()`: Factory function to create prompt learner per product class
- `back_to_3d_multi_class()`: Back-project 2D multi-class maps to 3D
- `compute_multi_class_metrics()`: Calculate per-defect metrics
```

**Step 2: Commit**

```bash
git add docs/MULTI_CLASS_DETECTION.md
git commit -m "docs: add multi-class anomaly detection documentation"
```

---

## Task 10: End-to-End Test Run

**Step 1: Run a quick test on a single class**

Run: `CUDA_VISIBLE_DEVICES=0 python test_multi_class.py --train_class bagel --test_class bagel --save_path ./test_results_multi_class/ --checkpoint_path ./checkpoint/epoch_15.pth --epoch 1`

Expected: Test runs successfully and outputs metrics

**Step 2: Verify output directory structure**

Run: `ls -la test_results_multi_class/`

Expected: `imgs/`, `log.txt` directories

**Step 3: Check the log file for metrics**

Run: `tail -50 test_results_multi_class/log.txt`

Expected output:
```
=== Overall Metrics ===
| objects   |   image_auroc |   pixel_auroc |
|-----------|--------------|--------------|
| bagel     |         XX.X |         XX.X |
| mean      |         XX.X |         XX.X |

=== Per-Defect-Type Metrics ===
| defect        |   auroc |   f1 |   ap |
|---------------|---------|------|------|
| combined      |   XX.X  | XX.X | XX.X |
| contamination |   XX.X  | XX.X | XX.X |
...
```

**Step 4: If successful, commit final documentation**

```bash
git add docs/plans/2026-03-02-multi-class-anomaly-detection.md
git commit -m "docs: complete multi-class implementation plan"
```

---

## Summary

This implementation plan extends PointAD with multi-class anomaly type classification, **keeping PointAD's core innovation of learnable prompts** while adding the ability to distinguish between different defect types.

### Key Differences from MultiADS

| Aspect | MultiADS | This Implementation (PointAD Multi-Class) |
|--------|----------|-----------------------------------------------|
| Prompts | Fixed prompt ensembles | **Learnable context vectors** (optimized during training) |
| Domain | 2D images | 3D point clouds + 2D rendering |
| Training | Only linear layer | End-to-end prompt learning |
| Features | Single-scale | Multi-scale features (layers 6,12,18,24) |

### Key Components

1. **Defect type mapping** for MVTec-3D AD's 9 unique defect types (excluding combined)
2. **Learnable multi-class prompt learner** - each defect type has its own context vectors optimized during training
3. **Multi-class loss functions** combining binary detection with fine-grained classification
4. **Per-defect metrics** (AUROC, F1, AP) for evaluation
5. **Back-projection adaptation** for 3D multi-class maps

The implementation maintains PointAD's hybrid 2D+3D representation and learnable prompt paradigm while adding the ability to classify specific defect types per pixel.
