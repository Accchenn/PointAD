# train_multi_class.py
#
# PointAD 多类别异常检测训练脚本
# 遵循原始 train.py 结构:
# - d2_pixel_loss: 2D像素级分割的 Focal Loss + Dice Loss (双通道)
# - d3_point_loss: 3D点级分割的 Dice Loss (双通道)
# - d2_image_loss: 2D视图级分类的 Dice Loss
# - d3_global_loss: 3D样本级分类的 Dice Loss
#
# 图像级分类使用二元 Dice Loss:
# - 类别 0: 正常 (good)
# - 类别 1: 异常 (所有缺陷类型的聚合概率)

import AnomalyCLIP_lib
import torch
import argparse
import torch.nn.functional as F
from prompts.prompt_learner_multi_class import AnomalyCLIP_PromptLearner_MultiClass, create_multi_class_prompt_learner
from loss import FocalLoss, BinaryDiceLoss, DiceLossClassification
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
    将2D多类别相似度图反向投影到3D空间。

    参数:
        d2_similarity_map: (B, H, W, n_classes) 相似度图
        d2_3d_cor: (B, nv, num_points, 3) 对应关系
        non_zero_index: (B, nv, num_points, 1) 有效点掩码
        num_classes: 缺陷类别数量
        ori_resolution: 原始图像分辨率

    返回:
        point_logits: (B, H, W, n_classes) 3D点logits
    """
    _, h, w, _ = d2_similarity_map.shape
    b, nv, num_points, _ = d2_3d_cor.shape
    device = d2_similarity_map.device

    xx = d2_3d_cor[:, :, :, 0].reshape(-1).long()
    yy = d2_3d_cor[:, :, :, 1].reshape(-1).long()
    nbatch = torch.repeat_interleave(torch.arange(0, b*nv)[:, None], num_points).reshape(-1).long().to(device)

    _, _, h_2d, w_2d = d2_similarity_map.shape
    xx = torch.clamp(xx, 0, w_2d - 1)
    yy = torch.clamp(yy, 0, h_2d - 1)

    # 从2D相似度图中提取
    point_logits = d2_similarity_map[nbatch, yy, xx, :]
    point_logits = point_logits.reshape(b, nv, num_points, num_classes)

    # 视图聚合
    vweights = torch.ones((1, nv, 1, 1)).to(device)
    vweights = vweights.reshape(1, -1, 1, 1)
    is_seen = d2_3d_cor[:, :, :, 2].reshape(b, nv, num_points, 1)

    point_logits = point_logits * vweights * is_seen * non_zero_index

    # 对可见视图取平均
    mask = is_seen.bool() | (~non_zero_index.bool())
    point_logits = point_logits.sum(1) / (mask.sum(1).clamp(min=1))
    point_logits = point_logits.reshape(b, h, w, num_classes)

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

    # 多类别可学习提示词学习器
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

    # 损失函数 (遵循原始 train.py 结构)
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    loss_dice_classification = DiceLossClassification()

    model.eval()
    prompt_learner.train()

    logger.info(f"Training multi-class anomaly detection for {args.train_dataset_name}")
    logger.info(f"Number of classes: {len(product_type2defect_type_mvtec_3d[args.train_dataset_name])}")

    for epoch in tqdm(range(args.epoch)):
        model.eval()
        prompt_learner.train()

        d2_pixel_loss_list = []   # Focal Loss (2D像素级)
        d3_point_loss_list = []   # Focal Loss (3D点级)
        d2_image_loss_list = []   # Dice Loss (2D视图级)
        d3_global_loss_list = []  # Dice Loss (3D样本级)

        for items in tqdm(train_dataloader):
            label = items['anomaly'].to(device)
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

            # 准备真值掩码
            render_gt_mask = items['d2_render_gt'].to(device)
            render_gt_mask[render_gt_mask > 0.5] = 1
            render_gt_mask[render_gt_mask <= 0.5] = 0
            render_gt_mask = render_gt_mask.reshape(-1, 1, h, w)

            with torch.no_grad():
                # 提取图像和patch特征
                result = model.encode_image(
                    render_image, args.features_list, DPAM_layer=20, pruning_config=None
                )
                if len(result) == 3:
                    image_features, patch_features, _ = result
                else:
                    image_features, patch_features = result
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # 获取多类别的可学习提示词
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)

            # 编码提示词以获取每个缺陷类型的文本特征嵌入
            text_features_encoded = []
            for i in range(prompts.shape[0]):
                single_prompt = prompts[i:i+1]
                single_tokenized = tokenized_prompts[i:i+1]
                encoded = model.encode_text_learn(single_prompt, single_tokenized, compound_prompts_text)
                text_features_encoded.append(encoded)

            # 堆叠并归一化文本特征
            # 对于多类别: encode_text_learn后的形状是 (n_classes, 1, 1, embed_dim)
            # 我们需要squeeze然后以不同方式处理二元分类
            text_features_stacked = torch.stack(text_features_encoded, dim=0)  # (n_classes, 1, 1, embed_dim)
            text_features_stacked = text_features_stacked.squeeze(1)  # (n_classes, 1, embed_dim)
            text_features_stacked = text_features_stacked.squeeze(1)  # (n_classes, embed_dim)
            text_features_stacked = text_features_stacked / text_features_stacked.norm(dim=-1, keepdim=True)

            # ===== 图像级分类 (Dice Loss) =====
            # 对于多类别二元分类: 类别 0 (good) vs 所有其他类别 (abnormal)
            # 图像与所有文本特征之间的相似度
            text_probs_all = ((image_features @ text_features_stacked.T) / 0.07).softmax(dim=-1)

            # 二元: good (类别 0) vs 任何缺陷 (类别 1+)
            # 创建二元logits: [log(good), log(abnormal)]
            log_prob_good = text_probs_all[:, 0:1]  # (B*nv, 1)
            log_prob_abnormal = text_probs_all[:, 1:].sum(dim=-1, keepdim=True)  # (B*nv, 1)
            text_probs_binary = torch.cat([log_prob_good, log_prob_abnormal], dim=1)  # (B*nv, 2)

            # d2_image_loss: 2D视图级分类的Dice Loss
            d2_render_anomaly_flat = d2_render_anomaly.reshape(-1).long()  # (B*nv,)
            d2_image_loss = F.cross_entropy(text_probs_binary, d2_render_anomaly_flat)
            
            # ===== 样本级别分类 (Dice Loss) =====
            # d3_global_loss: 3D样本级分类的Dice Loss
            text_probs_reshaped = text_probs_all.reshape(b, nv, -1)  # (B, nv, n_classes)
            text_probs_per_sample = text_probs_reshaped.mean(dim=1)  # (B, n_classes) - 对视图取平均
            # 为3D创建二元logits
            log_prob_good_3d = text_probs_per_sample[:, 0:1]  # (B, 1)
            log_prob_abnormal_3d = text_probs_per_sample[:, 1:].sum(dim=-1, keepdim=True)  # (B, 1)
            text_probs_binary_3d = torch.cat([log_prob_good_3d, log_prob_abnormal_3d], dim=1)  # (B, 2)
            d3_global_loss = F.cross_entropy(text_probs_binary_3d, label.long())

            # ===== 像素级分割 (MultiADS风格: 多类别 + 二元) =====
            # 获取patch特征
            patch_feature = patch_features[0]
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

            # 包含class token用于相似度计算
            patch_feature_with_class = patch_feature  # (B*nv, 577, embed_dim) 包含class token

            # 为每个缺陷类型计算相似度图 (多类别)
            # 遵循MultiADS: 计算每类相似度图
            similarity_maps_multi = []
            for class_idx in range(text_features_stacked.shape[0]):
                single_text_feature = text_features_stacked[class_idx:class_idx+1]  # (1, embed_dim)
                similarity, _ = AnomalyCLIP_lib.compute_similarity(patch_feature_with_class, single_text_feature)
                # similarity形状: (B*nv, 577, 1) - 包含class token
                # 排除class token并获取空间图
                similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], args.image_size)
                # similarity_map形状: (B*nv, H, W, 1)
                similarity_maps_multi.append(similarity_map)

            # 堆叠所有类别: (B*nv, H, W, num_classes) -> permute到 (B*nv, num_classes, H, W)
            num_classes = text_features_stacked.shape[0]
            similarity_map_multi = torch.cat(similarity_maps_multi, dim=-1).permute(0, 3, 1, 2)  # (B*nv, num_classes, H, W)

            # ===== 准备真值 (MultiADS风格) =====
            # gt_multi: 使用特定缺陷类型ID的多类别真值
            # gt_binary: 二元真值 (0=正常, 1=任何异常)
            gt_multi = render_gt_mask.squeeze(1).long()  # (B*nv, H, W)
            gt_binary = render_gt_mask.squeeze(1).long()  # (B*nv, H, W)

            # 扩展defect_type以匹配所有视图 (每个样本有nv个视图)
            # defect_type形状为 (B,) 但我们需要 (B*nv,)
            if isinstance(defect_type, list):
                # 为每个视图重复defect_type nv次
                defect_type_expanded = []
                for i in range(b):
                    defect_type_expanded.extend([defect_type[i]] * nv)
                defect_type_expanded = defect_type_expanded
            else:
                # 单个defect_type, 为所有样本和视图重复
                defect_type_expanded = [defect_type] * (b * nv)

            # 将defect_type映射到类别ID并更新真值
            for i in range(render_gt_mask.shape[0]):
                # 检查这是否是异常样本
                defect_type_i = defect_type_expanded[i]
                if defect_type_i != 'good':
                    # 获取缺陷类型ID
                    defect_id = defect_type_to_idx.get(defect_type_i, 1)  # 如果未找到默认为1
                    # 更新多类别真值: 用特定缺陷ID标记异常区域
                    mask = gt_multi[i] > 0
                    gt_multi[i][mask] = defect_id

            # ===== d2_pixel_loss: MultiADS风格损失 =====
            # 1. 多类别Focal Loss (使用特定缺陷类型)
            d2_pixel_loss = loss_focal(similarity_map_multi, gt_multi)

            # 2. 二元Dice Loss (聚合所有异常类别)
            # 对所有异常通道求和 ([:, 1:, :, :]) 得到二元异常概率
            similarity_map_binary_abnormal = torch.mean(similarity_map_multi[:, 1:, :, :], dim=1)  # (B*nv, H, W)
            # similarity_map_binary_abnormal = torch.sum(similarity_map_multi[:, 1:, :, :], dim=1)  # (B*nv, H, W)
            d2_pixel_loss += loss_dice(similarity_map_binary_abnormal, gt_binary)

            # 反向投影到3D (MultiADS风格: 保留所有类别)
            d3_similarity_map = back_to_3d_multi_class(
                similarity_map_multi.permute(0, 2, 3, 1), d2_3d_cor, non_zero_index, num_classes
            ).permute(0, 3, 1, 2)  # (B, num_classes, H, W)

            # ===== d3_point_loss: MultiADS风格损失 =====
            # 准备3D真值
            gt_3d_squeezed = gt.squeeze(1) if gt.dim() == 4 else gt
            gt_3d_multi = gt_3d_squeezed.clone()  # (B, H, W)

            # 将defect_type映射到3D的类别ID
            for i in range(gt_3d_squeezed.shape[0]):
                defect_type_i = defect_type[i] if isinstance(defect_type, list) else defect_type
                if defect_type_i != 'good':
                    defect_id = defect_type_to_idx.get(defect_type_i, 1)
                    mask = gt_3d_multi[i] > 0
                    gt_3d_multi[i][mask] = defect_id

            # 1. 多类别Focal Loss
            # d3_point_loss = loss_focal(d3_similarity_map, gt_3d_multi.long())

            # 2. 二元Dice Loss (聚合异常类别)
            d3_similarity_map_binary_abnormal = torch.mean(d3_similarity_map[:, 1:, :, :], dim=1) # (B, H, W)
            # d3_similarity_map_binary_abnormal = torch.sum(d3_similarity_map[:, 1:, :, :], dim=1).mean(keepdim=True)  # (B, H, W)
            d3_point_loss = loss_dice(d3_similarity_map_binary_abnormal, gt_3d_squeezed)

            optimizer.zero_grad()
            # 总损失 (遵循原始 train.py 结构)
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
    parser = argparse.ArgumentParser("PointAD-MultiClass", add_help=True)

    # 路径
    parser.add_argument("--train_data_path", type=str, default="./data/mvtec_3d_anomaly_detection")
    parser.add_argument("--save_path", type=str, default='./checkpoint_multi_class')

    # 模型
    parser.add_argument("--dataset", type=str, default="mvtec")
    parser.add_argument("--train_dataset_name", type=str, default="bagel")

    # AnomalyCLIP参数
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--DPAM_layer", type=int, default=20)

    # 训练
    parser.add_argument("--epoch", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=336)
    parser.add_argument("--point_size", type=int, default=336)

    # 其他
    parser.add_argument("--print_freq", type=int, default=1)
    parser.add_argument("--save_freq", type=int, default=5)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--finetune_from", type=str, default=None)

    args = parser.parse_args()

    setup_seed(args.seed)
    train(args)
