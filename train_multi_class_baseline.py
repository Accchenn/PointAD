# train_multi_class_baseline.py
#
# Baseline script for multi-class anomaly detection using ORIGINAL PointAD prompt design.
# This serves as a comparison baseline for train_multi_class.py
#
# Key differences from train_multi_class.py:
# - Uses AnomalyCLIP_PromptLearner (binary classification: normal vs abnormal)
# - Does NOT distinguish between specific defect types
# - All defect types are treated as a single "abnormal" class
#
# Following original train.py structure:
# - d2_pixel_loss: Focal Loss + Dice Loss for 2D pixel-level segmentation
# - d3_point_loss: Dice Loss for 3D point-level segmentation
# - d2_image_loss: Cross Entropy for 2D view-level classification
# - d3_global_loss: Cross Entropy for 3D sample-level classification

import AnomalyCLIP_lib
import torch
import argparse
import torch.nn.functional as F
from prompt_ensemble import AnomalyCLIP_PromptLearner
from loss import FocalLoss, BinaryDiceLoss
from utils import normalize, get_transform
from dataset import Dataset
from logger import get_logger
from tqdm import tqdm
import numpy as np
import os
import random

from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def back_to_3d(d2_similarity_map, d2_3d_cor, non_zero_index, ori_resolution=336):
    """
    Back-project 2D similarity map to 3D (from original train.py).
    
    Args:
        d2_similarity_map: (B, H, W, 2) similarity map (normal, abnormal)
        d2_3d_cor: (B, nv, num_points, 3) correspondence
        non_zero_index: (B, nv, num_points, 1) valid point mask
        ori_resolution: original image resolution
    
    Returns:
        point_logits: (B, H, W, 2) 3D point logits
    """
    h = torch.sqrt(torch.tensor(d2_3d_cor.shape[2])).int()
    w = h
    b, nv, num_points, _ = d2_3d_cor.shape
    xx = d2_3d_cor[:, :, :, 0].reshape(-1).long()
    yy = d2_3d_cor[:, :, :, 1].reshape(-1).long()
    nbatch = torch.repeat_interleave(torch.arange(0, b*nv)[:, None], num_points).reshape(-1).cuda().long()
    
    d2_similarity_map = d2_similarity_map.permute(0, 3, 1, 2)
    point_logits = d2_similarity_map[nbatch, :, yy, xx]
    point_logits = point_logits.reshape(b, nv, num_points, 2)
    vweights = torch.ones((1, nv, 1, 1))
    vweights = vweights.reshape(1, -1, 1, 1).to(point_logits.device)
    is_seen = d2_3d_cor[:, :, :, 2].reshape(b, nv, num_points, 1)
    point_logits = point_logits * vweights * is_seen * non_zero_index
    mask = is_seen.bool() | (~non_zero_index.bool())
    point_logits = point_logits.sum(1) / (mask.sum(1).clamp(min=1))
    point_logits = point_logits.reshape(b, h, w, 2)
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

    # Use ORIGINAL PointAD prompt learner (binary classification)
    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), AnomalyCLIP_parameters)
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

    # Loss functions (following original train.py structure)
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    model.eval()
    prompt_learner.train()

    # Get defect types for logging only
    defect_types = product_type2defect_type_mvtec_3d.get(args.train_dataset_name, ['good'])
    logger.info(f"Training BASELINE (binary) for {args.train_dataset_name}")
    logger.info(f"Original dataset has {len(defect_types)} classes: {defect_types}")
    logger.info(f"Baseline treats all defects as single 'abnormal' class")

    for epoch in tqdm(range(args.epoch)):
        model.eval()
        prompt_learner.train()

        d2_pixel_loss_list = []   # Focal Loss + Dice Loss (2D pixel-level)
        d3_point_loss_list = []   # Dice Loss (3D point-level)
        d2_image_loss_list = []   # Cross Entropy (2D view-level)
        d3_global_loss_list = []  # Cross Entropy (3D sample-level)

        for items in tqdm(train_dataloader):
            label = items['anomaly'].to(device)  # Binary: 0=normal, 1=abnormal (any defect)
            defect_type = items['defect_type']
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

            # Prepare ground truth masks
            render_gt_mask = items['d2_render_gt'].to(device)
            render_gt_mask[render_gt_mask > 0.5] = 1
            render_gt_mask[render_gt_mask <= 0.5] = 0
            render_gt_mask = render_gt_mask.reshape(-1, 1, h, w)

            with torch.no_grad():
                # Extract image and patch features
                result = model.encode_image(
                    render_image, args.features_list, DPAM_layer=20, pruning_config=None
                )
                if len(result) == 3:
                    image_features, patch_features, _ = result
                else:
                    image_features, patch_features = result
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Get learnable prompts using ORIGINAL binary design
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)
            
            # Encode prompts to get text feature embeddings
            # prompts shape: (2, seq_len, dim) - [normal, abnormal]
            text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
            
            # Chunk into normal and abnormal: (batch_size, 2, embed_dim)
            text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # ===== IMAGE-LEVEL CLASSIFICATION (Cross Entropy) =====
            # text_probs: (B*nv, 1, 2) -> similarity with [normal, abnormal]
            text_probs = image_features.unsqueeze(1) @ text_features.permute(0, 2, 1)
            text_probs = text_probs[:, 0, ...] / 0.07  # temperature scaling
            
            # d2_image_loss: Cross Entropy for 2D view-level classification
            d2_render_anomaly_flat = d2_render_anomaly.reshape(-1).long()
            d2_image_loss = F.cross_entropy(text_probs, d2_render_anomaly_flat)

            # d3_global_loss: Cross Entropy for 3D sample-level classification
            text_probs_reshaped = text_probs.reshape(b, nv, 2)  # (B, nv, 2)
            text_probs_per_sample = text_probs_reshaped.mean(dim=1)  # (B, 2) - average over views
            d3_global_loss = F.cross_entropy(text_probs_per_sample, label.long())

            # ===== PIXEL-LEVEL SEGMENTATION =====
            patch_feature = patch_features[0]
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

            # Compute similarity map using AnomalyCLIP_lib
            # text_features[0] shape: (batch_size, 2, embed_dim)
            similarity, _ = AnomalyCLIP_lib.compute_similarity(patch_feature, text_features[0])
            
            # similarity shape: (B*nv, num_patches+1, 2)
            # Get similarity map (exclude class token at index 0)
            similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], args.image_size)
            # similarity_map shape: (B*nv, H, W, 2)
            similarity_map = similarity_map.permute(0, 3, 1, 2)  # (B*nv, 2, H, W)

            # d2_pixel_loss: Combined Focal Loss + Dice Loss for 2D pixel-level segmentation
            d2_pixel_loss = 0
            d2_pixel_loss += loss_focal(similarity_map, render_gt_mask)
            d2_pixel_loss += loss_dice(similarity_map[:, 1, :, :], render_gt_mask)
            d2_pixel_loss += loss_dice(similarity_map[:, 0, :, :], 1 - render_gt_mask)

            # Back-project to 3D
            d3_similarity_map = back_to_3d(
                similarity_map.permute(0, 2, 3, 1), d2_3d_cor, non_zero_index
            ).permute(0, 3, 1, 2)

            # d3_point_loss: Dice Loss for 3D point-level segmentation
            gt_squeezed = gt.squeeze(1) if gt.dim() == 4 else gt
            d3_point_loss = 0
            d3_point_loss += loss_dice(d3_similarity_map[:, 1, :, :], gt_squeezed)
            d3_point_loss += loss_dice(d3_similarity_map[:, 0, :, :], 1 - gt_squeezed)

            optimizer.zero_grad()
            # Total loss (following original train.py structure)
            total_loss = (d3_point_loss + d2_pixel_loss + d3_global_loss + d2_image_loss)
            total_loss.backward()
            optimizer.step()

            d2_pixel_loss_list.append(d2_pixel_loss.item())
            d3_point_loss_list.append(d3_point_loss.item())
            d2_image_loss_list.append(d2_image_loss.item())
            d3_global_loss_list.append(d3_global_loss.item())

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
            print(f"Saved checkpoint to {ckp_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("PointAD-Baseline-MultiClass", add_help=True)

    # Path
    parser.add_argument("--train_data_path", type=str, default="./data/mvtec_3d_anomaly_detection")
    parser.add_argument("--save_path", type=str, default='./checkpoint_multi_class_baseline')

    # Model
    parser.add_argument("--dataset", type=str, default="mvtec")
    parser.add_argument("--train_dataset_name", type=str, default="bagel")

    # AnomalyCLIP parameters (same as original PointAD)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--DPAM_layer", type=int, default=20)

    # Training
    parser.add_argument("--epoch", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=336)
    parser.add_argument("--point_size", type=int, default=336)

    # Misc
    parser.add_argument("--print_freq", type=int, default=1)
    parser.add_argument("--save_freq", type=int, default=5)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--finetune_from", type=str, default=None)

    args = parser.parse_args()

    setup_seed(args.seed)
    train(args)
