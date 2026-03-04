from sklearn.metrics import auc, roc_auc_score, average_precision_score, f1_score, precision_recall_curve, pairwise, precision_score, recall_score
import numpy as np
from skimage import measure
from skimage.transform import resize

def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    # ref: https://github.com/gudovskiy/cflow-ad/blob/master/train.py
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / max_step
    pros, fprs, ths = [], [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th], binary_amaps[amaps > th] = 0, 1
        pro = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                pro.append(tp_pixels / region.area)
        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()
        pros.append(np.array(pro).mean())
        fprs.append(fpr)
        ths.append(th)
    pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
    idxes = fprs < expect_fpr
    fprs = fprs[idxes]
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    pro_auc = auc(fprs, pros[idxes])
    return pro_auc


def image_level_metrics(results, obj, metric, modality = 'pr_sp'):
    gt = results[obj]['gt_sp']
    pr = results[obj][modality]
    gt = np.array(gt)
    pr = np.array(pr)
    if metric == 'image-auroc':
        performance = roc_auc_score(gt, pr)
    elif metric == 'image-ap':
        performance = average_precision_score(gt, pr)
    elif metric == 'image-f1':
        # Find optimal threshold using F1 score
        performance = calculate_image_f1_score(gt, pr)

    return performance
    # table.append(str(np.round(performance * 100, decimals=1)))


def pixel_level_metrics(results, obj, metric, modality = 'anomaly_maps'):
    gt = results[obj]['imgs_masks']
    pr = results[obj][modality]
    gt = np.array(gt)
    pr = np.array(pr)

    # Handle dimension mismatch: resize gt to match pr resolution if needed
    # This happens when point cloud resolution (e.g., 18x18) differs from image resolution (e.g., 518x518)
    if gt.shape != pr.shape:
        if len(gt.shape) == 4:  # [B, 1, H, W] -> [B, H, W]
            gt = gt.squeeze(1)
        if len(pr.shape) == 4:  # [B, 1, H, W] -> [B, H, W]
            pr = pr.squeeze(1)

        # Resize gt to match pr resolution
        if gt.shape != pr.shape:
            pr_h, pr_w = pr.shape[-2:]
            gt_resized = []
            for i in range(gt.shape[0]):
                gt_resized.append(resize(gt[i], (pr_h, pr_w), order=0, preserve_range=True, anti_aliasing=False))
            gt = np.stack(gt_resized)

    if metric == 'pixel-auroc':
        performance = roc_auc_score(gt.ravel(), pr.ravel())
    elif metric == 'pixel-aupro':
        if len(gt.shape) == 4:
            gt = gt.squeeze(1)
        if len(pr.shape) == 4:
            pr = pr.squeeze(1)
        performance = cal_pro_score(gt, pr)
    elif metric == 'pixel-f1':
        # Calculate pixel-level F1 score
        performance = calculate_pixel_f1_score(gt, pr)
    return performance


# ========== F1 Score Related Functions ==========

def calculate_image_f1_score(gt, pr, average='binary'):
    """
    Calculate image-level F1 score

    Args:
        gt: Ground truth labels (numpy array), shape (N,)
        pr: Prediction scores (numpy array), shape (N,)
        average: Averaging method ('binary', 'micro', 'macro', 'weighted')

    Returns:
        float: F1 score
    """
    # Convert scores to binary predictions using threshold 0.5
    pr_binary = (pr > 0.5).astype(int)

    return f1_score(gt, pr_binary, average=average, zero_division=0)


def calculate_pixel_f1_score(gt, pr, average='binary', threshold=None):
    """
    Calculate pixel-level F1 score

    Args:
        gt: Ground truth masks (numpy array), shape (N, H, W) or (N, 1, H, W)
        pr: Prediction scores (numpy array), shape (N, H, W) or (N, 1, H, W)
        average: Averaging method ('binary', 'micro', 'macro', 'weighted')
        threshold: Threshold for binary conversion. If None, uses 0.5

    Returns:
        float: F1 score
    """
    # Handle different shapes
    if len(gt.shape) == 4:  # (N, 1, H, W) -> (N, H, W)
        gt = gt.squeeze(1)
    if len(pr.shape) == 4:
        pr = pr.squeeze(1)

    # Flatten
    gt_flat = gt.ravel()
    pr_flat = pr.ravel()

    # Convert to binary predictions
    if threshold is None:
        threshold = 0.5
    pr_binary = (pr_flat > threshold).astype(int)

    # For binary classification, ensure we have proper binary labels
    if average == 'binary':
        # Make sure gt is binary (0 or 1)
        gt_binary = (gt_flat > 0.5).astype(int)
        return f1_score(gt_binary, pr_binary, average='binary', zero_division=0)
    else:
        return f1_score(gt_flat, pr_binary, average=average, zero_division=0)


def calculate_optimal_threshold_f1(gt, pr, num_thresholds=100):
    """
    Find optimal threshold for F1 score

    Args:
        gt: Ground truth (numpy array)
        pr: Predictions (numpy array)
        num_thresholds: Number of thresholds to try

    Returns:
        tuple: (optimal_threshold, optimal_f1_score, all_thresholds, all_f1_scores)
    """
    thresholds = np.linspace(0, 1, num_thresholds)
    f1_scores = []

    gt_flat = gt.ravel() if len(gt.shape) > 1 else gt
    pr_flat = pr.ravel() if len(pr.shape) > 1 else pr

    for thresh in thresholds:
        pr_binary = (pr_flat > thresh).astype(int)
        gt_binary = (gt_flat > 0.5).astype(int) if gt_flat.max() <= 1 else gt_flat
        f1 = f1_score(gt_binary, pr_binary, average='binary', zero_division=0)
        f1_scores.append(f1)

    f1_scores = np.array(f1_scores)
    optimal_idx = np.argmax(f1_scores)

    return thresholds[optimal_idx], f1_scores[optimal_idx], thresholds, f1_scores


def calculate_pixel_precision_recall(gt, pr, threshold=0.5):
    """
    Calculate pixel-level precision and recall

    Args:
        gt: Ground truth masks
        pr: Prediction scores
        threshold: Threshold for binary conversion

    Returns:
        tuple: (precision, recall)
    """
    # Handle different shapes
    if len(gt.shape) == 4:
        gt = gt.squeeze(1)
    if len(pr.shape) == 4:
        pr = pr.squeeze(1)

    # Flatten
    gt_flat = gt.ravel()
    pr_flat = pr.ravel()

    # Convert to binary
    pr_binary = (pr_flat > threshold).astype(int)
    gt_binary = (gt_flat > 0.5).astype(int)

    precision = precision_score(gt_binary, pr_binary, average='binary', zero_division=0)
    recall = recall_score(gt_binary, pr_binary, average='binary', zero_division=0)

    return precision, recall


def calculate_f1_with_precision_recall(gt, pr, threshold=0.5):
    """
    Calculate F1 score along with precision and recall

    Args:
        gt: Ground truth masks
        pr: Prediction scores
        threshold: Threshold for binary conversion

    Returns:
        dict: Dictionary containing f1, precision, recall
    """
    precision, recall = calculate_pixel_precision_recall(gt, pr, threshold)
    f1 = calculate_pixel_f1_score(gt, pr, threshold=threshold)

    return {
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def image_level_f1_metrics(results, obj, modality='pr_sp'):
    """
    Calculate image-level F1 metrics

    Args:
        results: Results dictionary
        obj: Object name
        modality: Which prediction to use ('pr_sp', 'color_pr_sp', etc.)

    Returns:
        dict: Dictionary containing F1 metrics
    """
    gt = results[obj]['gt_sp']
    pr = results[obj][modality]
    gt = np.array(gt)
    pr = np.array(pr)

    # Find optimal threshold
    optimal_thresh, optimal_f1, thresholds, f1_scores = calculate_optimal_threshold_f1(gt, pr)

    # Calculate F1 at optimal threshold
    pr_binary_optimal = (pr > optimal_thresh).astype(int)
    f1_optimal = f1_score(gt, pr_binary_optimal, average='binary', zero_division=0)

    # Calculate precision and recall at optimal threshold
    precision = precision_score(gt, pr_binary_optimal, average='binary', zero_division=0)
    recall = recall_score(gt, pr_binary_optimal, average='binary', zero_division=0)

    return {
        'f1': f1_optimal,
        'f1_default_threshold': calculate_image_f1_score(gt, pr),  # F1 at threshold 0.5
        'precision': precision,
        'recall': recall,
        'optimal_threshold': optimal_thresh
    }


def pixel_level_f1_metrics(results, obj, modality='anomaly_maps'):
    """
    Calculate pixel-level F1 metrics

    Args:
        results: Results dictionary
        obj: Object name
        modality: Which prediction to use ('anomaly_maps', 'color_anomaly_maps', etc.)

    Returns:
        dict: Dictionary containing F1 metrics
    """
    gt = results[obj]['imgs_masks']
    pr = results[obj][modality]
    gt = np.array(gt)
    pr = np.array(pr)

    # Handle dimension mismatch
    if gt.shape != pr.shape:
        if len(gt.shape) == 4:
            gt = gt.squeeze(1)
        if len(pr.shape) == 4:
            pr = pr.squeeze(1)

        if gt.shape != pr.shape:
            pr_h, pr_w = pr.shape[-2:]
            gt_resized = []
            for i in range(gt.shape[0]):
                gt_resized.append(resize(gt[i], (pr_h, pr_w), order=0, preserve_range=True, anti_aliasing=False))
            gt = np.stack(gt_resized)

    # Find optimal threshold
    optimal_thresh, optimal_f1, thresholds, f1_scores = calculate_optimal_threshold_f1(gt, pr)

    # Calculate F1 at optimal threshold
    f1_optimal = calculate_pixel_f1_score(gt, pr, threshold=optimal_thresh)

    # Calculate F1 at default threshold 0.5
    f1_default = calculate_pixel_f1_score(gt, pr, threshold=0.5)

    # Calculate precision and recall at optimal threshold
    precision, recall = calculate_pixel_precision_recall(gt, pr, threshold=optimal_thresh)

    return {
        'f1': f1_optimal,
        'f1_default_threshold': f1_default,
        'precision': precision,
        'recall': recall,
        'optimal_threshold': optimal_thresh
    }
    