# utils_multi_class.py
#
# Shared utility functions for multi-class anomaly detection training
# Used by both train_multi_class.py and train_multi_seg.py

import torch
import torch.nn.functional as F
import AnomalyCLIP_lib
from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d, defect_type_to_idx


def get_defect_types(cls_names, product_type2defect_type):
    """
    Get defect types for each sample in the batch.

    Args:
        cls_names: List of class names (e.g., ['bagel', 'cookie'])
        product_type2defect_type: Dict mapping class names to defect type lists

    Returns:
        defect_types: List of defect type lists
        num_classes: Number of defect types for the first class
    """
    defect_types = [product_type2defect_type[cls] for cls in cls_names]
    num_classes = len(defect_types[0])
    return defect_types, num_classes


def encode_text_features(model, prompt_learner, defect_types, device):
    """
    Encode text features for each defect type using the prompt learner.

    Args:
        model: CLIP model
        prompt_learner: Multi-class prompt learner
        defect_types: List of defect type lists
        device: CUDA device

    Returns:
        text_features_encoded: List of text feature tensors
    """
    # Get prompts from prompt learner
    prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)

    text_features_encoded = []
    # Encode each class's prompt using model's encode_text_learn
    for i in range(prompts.shape[0]):
        single_prompt = prompts[i:i+1]
        single_tokenized = tokenized_prompts[i:i+1]
        encoded = model.encode_text_learn(single_prompt, single_tokenized, compound_prompts_text)
        text_features_encoded.append(encoded)

    return text_features_encoded


def prepare_multi_class_gt(b, nv, h, w, device, defect_types, cls_names, product_type2defect_type,
                            gt_masks, d2_render_gt):
    """
    Prepare multi-class ground truth for both 2D and 3D.

    Args:
        b: Batch size
        nv: Number of views
        h, w: Spatial dimensions
        device: CUDA device
        defect_types: List of defect type lists
        cls_names: List of class names
        product_type2defect_type: Dict mapping class names to defect type lists
        gt_masks: 3D ground truth masks (B, h, w)
        d2_render_gt: 2D rendered ground truth (B, nv, h, w)

    Returns:
        gt_multi_class: Multi-class GT for 3D (B, h, w)
        gt_multi_class_2d: Multi-class GT for 2D (B*nv, h, w)
        defect_type_indices: Defect type indices for each sample
    """
    num_classes = len(product_type2defect_type[cls_names[0]])

    # Extract defect type for each sample
    defect_type_indices = []
    for i in range(b):
        # For now, use the first defect type from the list
        # In practice, this should come from the dataset metadata
        defect_type_indices.append(defect_types[i][0])

    # Prepare 3D multi-class ground truth
    gt_multi_class = torch.zeros(b, h, w, device=device, dtype=torch.long)
    for i in range(b):
        defect_idx = product_type2defect_type[cls_names[i]].index(defect_type_indices[i])
        gt_multi_class[i] = defect_idx * gt_masks[i]  # 0 for background, defect_idx for defect pixels

    # Prepare 2D multi-class ground truth (for rendered views)
    gt_multi_class_2d = d2_render_gt.long()  # (B, nv, h, w)
    # Convert to class indices: 0 for background, 1+ for defect types
    for i in range(b):
        defect_idx = product_type2defect_type[cls_names[i]].index(defect_type_indices[i])
        # Set defect pixels to their class index
        mask = gt_multi_class_2d[i] > 0
        gt_multi_class_2d[i][mask] = defect_idx

    gt_multi_class_2d = gt_multi_class_2d.reshape(-1, h, w)  # (B*nv, h, w)

    return gt_multi_class, gt_multi_class_2d, defect_type_indices


def compute_image_level_similarity(image_features, text_features_encoded, temperature=100.0):
    """
    Compute image-level similarity with text features for classification.

    Args:
        image_features: (B*nv, embed_dim) image features
        text_features_encoded: List of (n_classes, embed_dim) text features
        temperature: Temperature scaling for softmax

    Returns:
        text_probs: (B*nv, n_classes) class probabilities
        text_features_stacked: (n_classes, embed_dim) stacked text features
    """
    # Stack text features: (n_classes, embed_dim)
    text_features_stacked = torch.stack(text_features_encoded).squeeze(1)
    text_features_stacked = text_features_stacked / text_features_stacked.norm(dim=-1, keepdim=True)

    # Compute similarity and apply softmax
    text_probs = ((image_features @ text_features_stacked.T) * temperature).softmax(dim=-1)

    return text_probs, text_features_stacked


def compute_pixel_level_similarity(patch_features, text_features_encoded, args, image_size):
    """
    Compute pixel-level similarity with text features for segmentation.

    Args:
        patch_features: Tuple of (B*nv, num_tokens, embed_dim) patch features
        text_features_encoded: List of (n_classes, embed_dim) text features
        args: Training arguments
        image_size: Target image size

    Returns:
        similarity_map: (B*nv, n_classes, H, W) similarity map
        text_features_norm: (n_classes, embed_dim) normalized text features
    """
    # Stack and normalize text features
    text_features_stacked = torch.stack(text_features_encoded).squeeze(1)
    text_features_norm = text_features_stacked / text_features_stacked.norm(dim=-1, keepdim=True)

    # Get patch tokens from the first layer
    patch_feature = patch_features[0]
    patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

    # Exclude class token (index 0)
    patch_tokens = patch_feature[:, 1:, :]  # (B*nv, num_patch_tokens, embed_dim)

    # Compute similarity: (B*nv, num_tokens, n_classes)
    similarity = torch.bmm(patch_tokens, text_features_norm.T.unsqueeze(0).expand(patch_tokens.shape[0], -1, -1))

    # Get similarity map: (B*nv, n_classes, H, W)
    similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity, args.image_size)
    similarity_map = similarity_map.permute(0, 3, 1, 2)  # (B*nv, n_classes, H, W)

    return similarity_map, text_features_norm


def back_to_3d_multi_class(d2_similarity_map, d2_3d_cor, non_zero_index, num_classes, ori_resolution=336):
    """
    Back-project 2D multi-class similarity map to 3D.

    Args:
        d2_similarity_map: (B*nv, n_classes, H, W) similarity map
        d2_3d_cor: (B, nv, num_points, 3) correspondence
        non_zero_index: (B, nv, num_points, 1) valid point mask
        num_classes: number of defect classes
        ori_resolution: original image resolution

    Returns:
        point_logits: (B, num_classes, h, w) 3D point logits
    """
    h = int(torch.sqrt(torch.tensor(d2_3d_cor.shape[2], dtype=torch.float32)))
    w = h
    b, nv, num_points, _ = d2_3d_cor.shape
    device = d2_similarity_map.device

    # Gather similarity values at corresponding 2D coordinates
    xx = d2_3d_cor[:, :, :, 0].reshape(-1).long()
    yy = d2_3d_cor[:, :, :, 1].reshape(-1).long()

    # Create batch index
    nbatch = torch.repeat_interleave(torch.arange(0, b*nv)[:, None], num_points).reshape(-1).long().to(device)

    # Clamp coordinates to valid range
    _, _, h_2d, w_2d = d2_similarity_map.shape
    xx = torch.clamp(xx, 0, w_2d - 1)
    yy = torch.clamp(yy, 0, h_2d - 1)

    # Gather from 2D similarity map
    point_logits = d2_similarity_map[nbatch, :, yy, xx]
    point_logits = point_logits.reshape(b, nv, num_points, num_classes)

    # View aggregation
    vweights = torch.ones((1, nv, 1, 1)).to(device)
    vweights = vweights.reshape(1, -1, 1, 1)
    is_seen = d2_3d_cor[:, :, :, 2].reshape(b, nv, num_points, 1)

    point_logits = point_logits * vweights * is_seen * non_zero_index

    # Average over visible views
    mask = is_seen.bool() | (~non_zero_index.bool())
    point_logits = point_logits.sum(1) / (mask.sum(1).clamp(min=1))
    point_logits = point_logits.reshape(b, num_classes, h, w)

    return point_logits
