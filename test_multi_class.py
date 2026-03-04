# test_multi_class.py
#
# Multi-class anomaly detection testing for PointAD
# Tests the trained multi-class prompt learner and computes per-defect metrics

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
    h = int(torch.sqrt(torch.tensor(d2_3d_cor.shape[2], dtype=torch.float32)))
    w = h
    b, nv, num_points, _ = d2_3d_cor.shape

    d2_similarity_map_flat = d2_similarity_map.permute(0, 2, 3, 1)  # (B*nv, H, W, num_classes)

    xx = d2_3d_cor[:, :, :, 0].reshape(-1).long()
    yy = d2_3d_cor[:, :, :, 1].reshape(-1).long()
    nbatch = torch.repeat_interleave(torch.arange(0, b*nv)[:, None], num_points).reshape(-1).long()

    h_2d, w_2d = d2_similarity_map.shape[2], d2_similarity_map.shape[3]
    xx = torch.clamp(xx, 0, h_2d - 1)
    yy = torch.clamp(yy, 0, w_2d - 1)

    # Gather from 2D similarity map
    point_logits = d2_similarity_map_flat[nbatch, yy, xx]
    point_logits = point_logits.reshape(b, nv, num_points, num_classes)

    vweights = torch.ones((1, nv, 1, 1)).to(point_logits.device)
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

    # Load multi-class prompt learner
    prompt_learner = create_multi_class_prompt_learner(
        model.to("cpu"),
        AnomalyCLIP_parameters,
        train_class
    )
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
    prompt_learner.load_state_dict(checkpoint["prompt_learner"])
    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=args.dpam_layer)

    model.eval()
    prompt_learner.eval()

    for items in tqdm(test_dataloader):
        image = items['img'].to(device)
        cls_name = items['cls_name'][0]
        defect_type = items['defect_type'][0]
        gt_mask = items['img_mask']
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

        # Create multi-class ground truth
        defect_types = product_type2defect_type_mvtec_3d.get(cls_name, ['good'])
        num_classes = len(defect_types)

        # Get defect index for this class
        try:
            defect_idx = defect_types.index(defect_type)
        except ValueError:
            defect_idx = 0  # Default to 'good' if not found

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
            result = model.visual(
                render_image.type(model.dtype),
                features_list,
                DPAM_layer=20,
                pruning_config=None
            )
            if len(result) == 3:
                image_features, patch_features, _ = result
            else:
                image_features, patch_features = result

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Get multi-class text features from prompt learner
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner()

            # Encode prompts for each class
            text_features_encoded = []
            for i in range(prompts.shape[0]):
                single_prompt = prompts[i:i+1]
                single_tokenized = tokenized_prompts[i:i+1]
                encoded = model.encode_text_learn(single_prompt, single_tokenized, compound_prompts_text)
                text_features_encoded.append(encoded)

            text_features_stacked = torch.stack(text_features_encoded).squeeze(1)
            text_features_stacked = text_features_stacked / text_features_stacked.norm(dim=-1, keepdim=True)

            # Image-level prediction (binary: normal vs abnormal)
            text_probs = ((image_features @ text_features_stacked.T) * 100.).softmax(dim=-1)
            abnormal_prob = text_probs[:, 1:].sum(dim=-1)  # Sum all abnormal classes
            results[cls_name]['pr_sp'].append(abnormal_prob.max().cpu().item())

            # Pixel-level prediction (multi-class)
            patch_feature = patch_features[0]
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
            patch_feature = patch_feature[:, 1:, :]

            # Compute similarity with each defect type
            text_features_expanded = text_features_stacked.T.unsqueeze(0).expand(patch_feature.shape[0], -1, -1)
            similarity = torch.bmm(patch_feature, text_features_expanded)

            # Get similarity map: (B*nv, n_classes, H, W)
            similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity, args.image_size)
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
        num_classes = len(defect_mapping.get(obj, ['good']))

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
        pr_class_probs = np.concatenate([
            F.one_hot(r.long(), num_classes).numpy().reshape(-1, num_classes)
            for r in results[obj]['class_maps']
        ])

        # Filter out background pixels for defect-specific metrics
        defect_mask = gt_class > 0
        if defect_mask.sum() > 0:
            gt_class_defect = gt_class[defect_mask]
            pr_class_defect = pr_class_probs[defect_mask]

            for class_idx, defect_name in enumerate(defect_mapping.get(obj, ['good'])):
                if class_idx == 0:  # Skip 'good' class
                    continue

                class_mask = gt_class_defect == class_idx
                if class_mask.sum() > 0:
                    # AUROC for this defect type (one-vs-rest)
                    gt_binary = (gt_class_defect == class_idx).astype(int)
                    pr_binary = pr_class_defect[:, class_idx]

                    try:
                        class_auroc = roc_auc_score(gt_binary, pr_binary)
                        class_f1 = f1_score(gt_binary, (pr_binary > 0.5).astype(int), zero_division=0)
                        class_ap = average_precision_score(gt_binary, pr_binary)

                        if defect_name not in defect_auroc:
                            defect_auroc[defect_name] = []
                            defect_f1[defect_name] = []
                            defect_ap[defect_name] = []

                        defect_auroc[defect_name].append(class_auroc)
                        defect_f1[defect_name].append(class_f1)
                        defect_ap[defect_name].append(class_ap)
                    except Exception:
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
    from prompts.prompt_learner_multi_class import tokenize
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

    # Create save directory if it doesn't exist
    os.makedirs(args.save_path, exist_ok=True)

    test(args)
