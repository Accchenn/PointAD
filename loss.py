import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp

class FocalLoss(nn.Module):
    """
    copy from: https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
    This is a implementation of Focal Loss with smooth label cross entropy supported which is proposed in
    'Focal Loss for Dense Object Detection. (https://arxiv.org/abs/1708.02002)'
        Focal_Loss= -1*alpha*(1-pt)*log(pt)
    :param alpha: (tensor) 3D or 4D the scalar factor for this criterion
    :param gamma: (float,double) gamma > 0 reduces the relative loss for well-classified examples (p>0.5) putting more
                    focus on hard misclassified example
    :param smooth: (float,double) smooth value when cross entropy
    :param balance_index: (int) balance class index, should be specific when alpha is float
    :param size_average: (bool, optional) By default, the losses are averaged over each loss element in the batch.
    """

    def __init__(self, apply_nonlin=None, alpha=None, gamma=2, balance_index=0, smooth=1e-5, size_average=True):
        super(FocalLoss, self).__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average

        if self.smooth is not None:
            if self.smooth < 0 or self.smooth > 1.0:
                raise ValueError('smooth value should be in [0,1]')

    def forward(self, logit, target):
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)
        num_class = logit.shape[1]

        if logit.dim() > 2:
            # N,C,d1,d2 -> N,C,m (m=d1*d2*...)
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))
        target = torch.squeeze(target, 1)
        target = target.view(-1, 1)
        alpha = self.alpha

        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_class
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
        elif isinstance(alpha, float):
            alpha = torch.ones(num_class, 1)
            alpha = alpha * (1 - self.alpha)
            alpha[self.balance_index] = self.alpha

        else:
            raise TypeError('Not support alpha type')

        if alpha.device != logit.device:
            alpha = alpha.to(logit.device)

        idx = target.cpu().long()

        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if one_hot_key.device != logit.device:
            one_hot_key = one_hot_key.to(logit.device)

        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth)
        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        gamma = self.gamma

        alpha = alpha[idx]
        alpha = torch.squeeze(alpha)
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt

        if self.size_average:
            loss = loss.mean()
        return loss


class BinaryDiceLoss(nn.Module):
    def __init__(self):
        super(BinaryDiceLoss, self).__init__()

    def forward(self, input, targets):
        # 获取每个批次的大小 N
        N = targets.size()[0]
        # 平滑变量
        smooth = 1
        # 将宽高 reshape 到同一纬度 (使用 reshape 而不是 view 以避免非连续张量问题)
        input_flat = input.reshape(N, -1)
        targets_flat = targets.reshape(N, -1)

        intersection = input_flat * targets_flat
        N_dice_eff = (2 * intersection.sum(1) + smooth) / (input_flat.sum(1) + targets_flat.sum(1) + smooth)
        # 计算一个批次中平均每张图的损失
        loss = 1 - N_dice_eff.sum() / N
        return loss
    
def smooth(arr, lamda1):
    new_array = arr
    arr2 = torch.zeros_like(arr)
    arr2[:, :-1, :] = arr[:, 1:, :]
    arr2[:, -1, :] = arr[:, -1, :]

    new_array2 = torch.zeros_like(new_array)
    new_array2[:, :, :-1] = new_array[:, :, 1:]
    new_array2[:, :, -1] = new_array[:, :, -1]
    loss = (torch.sum((arr2 - arr) ** 2) + torch.sum((new_array2 - new_array) ** 2)) / 2
    return lamda1 * loss

def sparsity(arr, target, lamda2):
    if target == 0:
        loss = torch.mean(torch.norm(arr, dim=0))
    else:
        loss = torch.mean(torch.norm(1-arr, dim=0))
    return lamda2 * loss


class DiceLossClassification(nn.Module):
    """
    Dice Loss for classification tasks.

    For binary classification: computes Dice coefficient between predicted probabilities
    and one-hot encoded labels.

    Dice Loss = 1 - (2 * intersection + smooth) / (sum_pred + sum_target + smooth)

    Args:
        smooth (float): Smoothing factor to avoid division by zero. Default: 1.0
    """
    def __init__(self, smooth=1.0):
        super(DiceLossClassification, self).__init__()
        self.smooth = smooth

    def forward(self, probs, targets):
        """
        Args:
            probs: (N, C) predicted probabilities for each class (softmax output)
            targets: (N,) class indices in [0, C-1]

        Returns:
            loss: scalar Dice loss
        """
        N, C = probs.shape

        # Convert targets to one-hot encoding
        targets_one_hot = F.one_hot(targets.long(), num_classes=C).float()  # (N, C)

        # Flatten
        probs_flat = probs.reshape(N, -1)  # (N, C)
        targets_flat = targets_one_hot.reshape(N, -1)  # (N, C)

        # Compute intersection and sums per sample
        intersection = (probs_flat * targets_flat).sum(dim=1)  # (N,)
        sum_pred = probs_flat.sum(dim=1)  # (N,)
        sum_target = targets_flat.sum(dim=1)  # (N,)

        # Dice coefficient per sample
        dice = (2 * intersection + self.smooth) / (sum_pred + sum_target + self.smooth)

        # Average over batch
        loss = 1 - dice.mean()
        return loss


class MultiClassFocalLoss(nn.Module):
    """
    Multi-class Focal Loss for classification/segmentation.

    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)

    where:
        - p_t is the predicted probability for the true class
        - gamma is the focusing parameter (default: 2.0)
        - alpha is the class weight parameter (optional)

    Args:
        alpha (float or list): Weighting factor for each class.
            If float, it's used as the weight for all classes.
            If list, it should have length equal to num_classes.
            Default: None (no class weighting)
        gamma (float): Focusing parameter. Higher gamma increases
            focus on hard examples. Default: 2.0
        reduction (str): 'mean' or 'none'. Default: 'mean'
        ignore_index (int): Target value that is ignored and does not
            contribute to the input gradient. Default: -100
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean', ignore_index=-100):
        super(MultiClassFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        """
        Args:
            logits: (N, C, ...) raw unnormalized scores
            target: (N, ...) class indices in [0, C-1]

        Returns:
            loss: scalar or (N, ...) depending on reduction
        """
        num_classes = logits.shape[1]

        # Compute softmax probabilities
        probs = F.softmax(logits, dim=1)

        # Create mask for ignored indices
        mask = target != self.ignore_index

        # Get probability of the true class
        # target needs to be expanded to match probs dimensions
        target_one_hot = F.one_hot(target.clamp(min=0), num_classes=num_classes)
        target_one_hot = target_one_hot.permute(0, -1, *tuple(range(1, target.ndim)))

        # Extract p_t: probability of the true class for each pixel
        p_t = (probs * target_one_hot).sum(dim=1)  # (N, ...)

        # Compute log probabilities
        log_p_t = torch.log(p_t.clamp(min=1e-10))

        # Compute focal term: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma

        # Compute alpha weights
        if self.alpha is not None:
            if isinstance(self.alpha, (list, np.ndarray)):
                assert len(self.alpha) == num_classes
                alpha = torch.tensor(self.alpha, dtype=torch.float32, device=logits.device)
            elif isinstance(self.alpha, float):
                alpha = torch.ones(num_classes, dtype=torch.float32, device=logits.device) * self.alpha
            else:
                raise TypeError(f'Unsupported alpha type: {type(self.alpha)}')

            # Get alpha for the true class
            alpha_t = (alpha.view(1, -1, *([1] * (target.ndim - 1))) * target_one_hot).sum(dim=1)
        else:
            alpha_t = 1.0

        # Compute focal loss
        loss = -alpha_t * focal_weight * log_p_t

        # Apply mask for ignored indices
        if mask.any():
            loss = loss * mask.float()

        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean() if mask.any() else loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")