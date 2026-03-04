# train_multi_seg.py
#
# Multi-class SEGMENTATION training for PointAD
# Focuses on pixel-level defect type segmentation
# Following MultiADS train_multi_seg.py approach

import AnomalyCLIP_lib
import torch
import argparse
import torch.nn.functional as F
from prompts.prompt_learner_multi_class import AnomalyCLIP_PromptLearner_MultiClass, create_multi_class_prompt_learner
from loss import MultiClassFocalLoss
from utils import normalize, get_transform
from utils_multi_class import (
    get_defect_types,
    encode_text_features,
    prepare_multi_class_gt,
    compute_pixel_level_similarity,
    back_to_3d_multi_class
)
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
    prompt_learner = create_multi_class_prompt_learner(
        model.to("cpu"),
        AnomalyCLIP_parameters,
        args.train_dataset_name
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

    # Loss function for SEGMENTATION
    # Multi-class Focal Loss: learn to distinguish defect types
    loss_focal = MultiClassFocalLoss(
        alpha=args.focal_alpha,
        gamma=args.focal_gamma,
        reduction='mean'
    )

    model.eval()
    prompt_learner.train()

    logger.info(f"Training segmentation for {args.train_dataset_name}")
    logger.info(f"Number of classes: {len(product_type2defect_type_mvtec_3d[args.train_dataset_name])}")

    for epoch in tqdm(range(args.epoch)):
        model.eval()
        prompt_learner.train()

        d2_pixel_loss_list = []  # Multi-class focal loss (2D)
        d3_point_loss_list = []  # Multi-class focal loss (3D)

        for items in tqdm(train_dataloader):
            label = items['anomaly']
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

            # Get defect types for this batch
            defect_types, num_classes = get_defect_types(cls_name, product_type2defect_type_mvtec_3d)

            # Prepare multi-class ground truth
            d2_render_gt = items['d2_render_gt'].to(device)
            gt_multi_class, gt_multi_class_2d, defect_type_indices = prepare_multi_class_gt(
                b, nv, h, w, device, defect_types, cls_name,
                product_type2defect_type_mvtec_3d, gt, d2_render_gt
            )

            # Encode text features for each defect type (needs gradients for prompt learner)
            text_features_encoded = encode_text_features(model, prompt_learner, defect_types, device)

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

            # SEGMENTATION: Pixel-level prediction
            # Compute pixel-level similarity map
            similarity_map, _ = compute_pixel_level_similarity(
                patch_features, text_features_encoded, args, args.image_size
            )

            # Prepare multi-class ground truth for 2D renders
            gt_multi_class_2d = gt_multi_class.unsqueeze(1).repeat(1, nv, 1, 1)
            gt_multi_class_2d = gt_multi_class_2d.reshape(-1, h, w)

            # 2D pixel loss (multi-class with focal loss)
            similarity_map_resized = F.interpolate(similarity_map, size=(h, w), mode='bilinear', align_corners=False)
            d2_pixel_loss = loss_focal(similarity_map_resized, gt_multi_class_2d)

            # Back-project to 3D
            d3_similarity_map = back_to_3d_multi_class(
                similarity_map, d2_3d_cor, non_zero_index, num_classes
            )

            # 3D point loss (multi-class with focal loss)
            d3_point_loss = loss_focal(d3_similarity_map, gt_multi_class)

            optimizer.zero_grad()
            # Total loss: ONLY multi-class focal losses (segmentation)
            total_loss = d3_point_loss + d2_pixel_loss
            total_loss.backward()
            optimizer.step()

            d2_pixel_loss_list.append(d2_pixel_loss.item())
            d3_point_loss_list.append(d3_point_loss.item())

        if (epoch + 1) % args.print_freq == 0:
            logger.info(
                'epoch [{}/{}], d2_pixel_loss:{:.4f}, d3_point_loss:{:.4f}'.format(
                    epoch + 1, args.epoch,
                    np.mean(d2_pixel_loss_list),
                    np.mean(d3_point_loss_list)
                )
            )

        if (epoch + 1) % args.save_freq == 0:
            ckp_path = os.path.join(args.save_path, 'epoch_' + str(epoch + 1) + '.pth')
            torch.save({"prompt_learner": prompt_learner.state_dict()}, ckp_path)
            print(f"Saved checkpoint to {ckp_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("PointAD-MultiClass-Seg", add_help=True)

    # Path
    parser.add_argument("--train_data_path", type=str, default="./data/mvtec_3d_anomaly_detection")
    parser.add_argument("--save_path", type=str, default='./checkpoint_multi_seg')

    # Model
    parser.add_argument("--dataset", type=str, default="mvtec")
    parser.add_argument("--train_dataset_name", type=str, default="bagel")

    # AnomalyCLIP parameters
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

    # Loss
    parser.add_argument("--focal_alpha", type=float, default=None)
    parser.add_argument("--focal_gamma", type=float, default=2.0)

    # Misc
    parser.add_argument("--print_freq", type=int, default=1)
    parser.add_argument("--save_freq", type=int, default=5)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--finetune_from", type=str, default=None)

    args = parser.parse_args()

    setup_seed(args.seed)
    train(args)
