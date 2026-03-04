import cv2
import os
from utils import normalize
import numpy as np
import torch

def visualizer(pathes, anomaly_map, img_size, save_path, cls_name, modality='point'):
    for idx, path in enumerate(pathes):
        cls = path.split('/')[-2]
        filename = path.split('/')[-1]
        vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
        mask = normalize(anomaly_map[idx])
        vis = apply_ad_scoremap(vis, mask)
        vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
        save_vis = os.path.join(save_path, 'imgs', modality, cls_name[idx], cls)
        if not os.path.exists(save_vis):
            os.makedirs(save_vis)
        cv2.imwrite(os.path.join(save_vis, filename), vis)

def apply_ad_scoremap(image, scoremap, alpha=0.5):
    np_image = np.asarray(image, dtype=float)
    scoremap = (scoremap * 255).astype(np.uint8)
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)

def visualize_pruning_mask(image, pruning_indices, grid_size, save_path):
    """
    Visualizes the pruning mask.
    
    Args:
        image: [Batch, 3, H, W] - Input image tensor (normalized).
        pruning_indices: [Batch, K] - Indices of kept tokens (1-based, 0 is CLS).
        grid_size: (gh, gw) - Grid size of patches (e.g., 24x24).
        save_path: str - Path to save the visualization.
    """
    # Assuming batch size 1 for simplicity in visualization, or taking the first element
    if image.dim() == 4:
        img_tensor = image[0] # [3, H, W]
    else:
        img_tensor = image
        
    if pruning_indices.dim() == 2:
        indices = pruning_indices[0] # [K]
    else:
        indices = pruning_indices

    # Denormalize image for visualization
    # Assuming standard ImageNet normalization was used: mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=img_tensor.device).view(3, 1, 1)
    
    img_vis = img_tensor * std + mean
    img_vis = torch.clamp(img_vis, 0, 1)
    img_vis = img_vis.permute(1, 2, 0).cpu().numpy() # [H, W, 3]
    img_vis = (img_vis * 255).astype(np.uint8)
    img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)

    gh, gw = grid_size
    num_patches = gh * gw
    
    # Create mask
    # Indices are 1-based (0 is CLS). We only care about patches (1 to num_patches).
    # Filter out CLS token index if present (usually 0)
    indices = indices[indices > 0] 
    indices = indices - 1 # Convert to 0-based patch indices
    
    mask = torch.zeros(num_patches, device=indices.device)
    mask[indices] = 1
    
    # Reshape to grid
    mask = mask.view(gh, gw)
    mask = mask.cpu().numpy().astype(np.uint8)
    
    # Resize mask to image size
    H, W = img_vis.shape[:2]
    mask_resized = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    
    # Create overlay
    # Darken pruned areas
    # kept areas (mask=1) -> original brightness
    # pruned areas (mask=0) -> darker
    
    overlay = img_vis.copy()
    # Darken pruned regions
    pruned_region = mask_resized == 0
    overlay[pruned_region] = (overlay[pruned_region] * 0.3).astype(np.uint8)
    
    # Draw grid lines (optional)
    # step_x = W // gw
    # step_y = H // gh
    # for i in range(1, gw):
    #     cv2.line(overlay, (i * step_x, 0), (i * step_x, H), (0, 255, 0), 1)
    # for i in range(1, gh):
    #     cv2.line(overlay, (0, i * step_y), (W, i * step_y), (0, 255, 0), 1)

    # Save
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    cv2.imwrite(save_path, overlay)
    print(f"Saved pruning visualization to {save_path}")
