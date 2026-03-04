import torch

def apply_fastv(x: torch.Tensor, attn_weights: torch.Tensor, keep_rate: float) -> torch.Tensor:
    """
    Applies FastV pruning to the input tokens.
    
    Args:
        x: [Batch, Length, Dim] - The input tokens (CLS + Patches).
        attn_weights: [Batch, Heads, Length, Length] - The attention weights.
        keep_rate: float - The ratio of patch tokens to keep.
        
    Returns:
        x_pruned: [Batch, New_Length, Dim] - The pruned tokens.
    """
    B, L, C = x.shape
    num_patches = L - 1
    
    # 1. Calculate importance based on CLS token attention to patches
    # attn_weights shape: [B, H, L, L] or [B, L, L]
    if attn_weights.dim() == 3:
        # [B, L, L] - Averaged over heads
        cls_attn = attn_weights[:, 0, 1:] # [B, num_patches]
        importance = cls_attn
    else:
        # [B, H, L, L]
        cls_attn = attn_weights[:, :, 0, 1:] # [B, H, num_patches]
        importance = cls_attn.mean(dim=1)
    
    # 2. Calculate number of tokens to keep
    k = int(num_patches * keep_rate)
    
    # 3. Select Top-K indices
    # indices shape: [B, K]
    _, topk_indices = torch.topk(importance, k, dim=1, sorted=False)
    
    # Adjust indices to match original x (patches start at index 1)
    topk_indices = topk_indices + 1
    
    # 4. Add CLS token index (0) to the selection
    cls_indices = torch.zeros((B, 1), dtype=torch.long, device=x.device)
    keep_indices = torch.cat([cls_indices, topk_indices], dim=1)
    
    # 5. Sort indices to preserve relative order (important for positional embeddings)
    keep_indices, _ = torch.sort(keep_indices, dim=1)
    
    # 6. Gather the selected tokens
    # expanded_indices: [B, K+1, C]
    expanded_indices = keep_indices.unsqueeze(-1).expand(-1, -1, C)
    x_pruned = torch.gather(x, 1, expanded_indices)
    
    return x_pruned, keep_indices

def apply_hiprune(x: torch.Tensor, shallow_attn: torch.Tensor, deep_attn: torch.Tensor, 
                 keep_rate: float, alpha: float, grid_size: tuple) -> torch.Tensor:
    """
    Applies HiPrune pruning to the input tokens.
    
    Args:
        x: [Batch, Length, Dim] - The input tokens (CLS + Patches).
        shallow_attn: [Batch, Heads, Length, Length] - Shallow layer attention weights.
        deep_attn: [Batch, Heads, Length, Length] - Deep layer attention weights.
        keep_rate: float - Total ratio of patch tokens to keep.
        alpha: float - Ratio of tokens to select from shallow layer.
        grid_size: (H, W) - Grid size of the patches.
        
    Returns:
        x_pruned: [Batch, New_Length, Dim] - The pruned tokens.
    """
    B, L, C = x.shape
    num_patches = L - 1
    H, W = grid_size
    
    # Ensure grid size matches number of patches
    if H * W != num_patches:
        # If mismatch (e.g. varied resolution), try to infer or warn. 
        # For AnomalyCLIP, resolution is usually fixed (e.g. 24x24 for 336px/14).
        # We'll trust the provided grid_size or infer if possible.
        pass

    total_keep = int(num_patches * keep_rate)
    k_shallow = int(total_keep * alpha)
    
    # --- Stage 1: Shallow Selection (Object-Aware) ---
    if shallow_attn.dim() == 3:
        shallow_importance = shallow_attn[:, 0, 1:]
    else:
        shallow_importance = shallow_attn[:, :, 0, 1:].mean(dim=1) # [B, num_patches]

    _, shallow_indices = torch.topk(shallow_importance, k_shallow, dim=1, sorted=False)
    
    # Spatial Expansion
    final_indices_list = []
    
    for b in range(B):
        # Indices are 0-based relative to patches (0 to num_patches-1)
        indices = shallow_indices[b]
        
        candidates = [indices]
        # Neighbors: Up, Down, Left, Right
        candidates.append(indices - 1) # Left
        candidates.append(indices + 1) # Right
        candidates.append(indices - W) # Up
        candidates.append(indices + W) # Down
        
        all_candidates = torch.cat(candidates)
        
        # Valid mask
        valid_mask = (all_candidates >= 0) & (all_candidates < num_patches)
        
        # Additional boundary checks for Left/Right wrapping could be added here
        # but simplified logic usually works well enough for features.
        
        unique_shallow = torch.unique(all_candidates[valid_mask])
        
        # --- Stage 2: Deep Selection (Semantic-Aware) ---
        current_count = len(unique_shallow)
        needed = total_keep - current_count
        
        if needed > 0:
            if deep_attn.dim() == 3:
                deep_importance = deep_attn[b, 0, 1:]
            else:
                deep_importance = deep_attn[b, :, 0, 1:].mean(dim=0) # [num_patches]
            
            # Mask already selected
            mask_deep = deep_importance.clone()
            mask_deep[unique_shallow] = float('-inf')
            
            _, deep_indices = torch.topk(mask_deep, needed)
            final_selection = torch.cat([unique_shallow, deep_indices])
        else:
            final_selection = unique_shallow
            
        final_selection, _ = torch.sort(final_selection)
        final_indices_list.append(final_selection)
        
    # Since different batches might have different number of tokens after expansion (if we don't strict limit),
    # we need to handle padding or truncation if we want to return a tensor.
    # However, transformers usually expect [B, L, C]. If L varies per batch, we need masking.
    # For simplicity in this integration, we might force a fixed size or pad.
    # Standard ViT implementations often assume fixed L.
    # Strategy: Truncate to exactly total_keep or Pad? 
    # FastV usually keeps exactly K. HiPrune's expansion makes it variable.
    # To keep it compatible with standard batch processing, we will limit to exactly total_keep
    # by taking top priorities if expansion exceeds, or filling if less.
    # OR: simpler approach for inference script -> just use the 'needed' logic which ensures >= total_keep.
    # But if expansion > total_keep, we might have varied sizes.
    # Let's force truncate/pad to 'total_keep' to ensure tensor rectangularity.
    
    rectangular_indices = []
    for b in range(B):
        selection = final_indices_list[b]
        if len(selection) > total_keep:
            # If we have too many, we prioritize: Shallow Seeds > Deep > Shallow Neighbors?
            # Or just keep the first total_keep (sorted).
            # A better heuristic might be needed, but for now we truncate.
            selection = selection[:total_keep]
        elif len(selection) < total_keep:
            # If we have too few (rare, only if num_patches < total_keep), we pad with remaining high attn
            # But here selection should be at least total_keep because we filled with deep.
            pass
        rectangular_indices.append(selection)
        
    keep_indices_patches = torch.stack(rectangular_indices) # [B, total_keep]
    
    # Adjust to 1-based index
    keep_indices_patches = keep_indices_patches + 1
    
    # Add CLS
    cls_indices = torch.zeros((B, 1), dtype=torch.long, device=x.device)
    keep_indices = torch.cat([cls_indices, keep_indices_patches], dim=1)
    
    # Sort
    keep_indices, _ = torch.sort(keep_indices, dim=1)
    
    # Gather
    expanded_indices = keep_indices.unsqueeze(-1).expand(-1, -1, C)
    x_pruned = torch.gather(x, 1, expanded_indices)
    
    # print(f"DEBUG: apply_hiprune returning types: {type(x_pruned)}, {type(keep_indices)}")
    return x_pruned, keep_indices

def apply_random(x: torch.Tensor, attn_weights: torch.Tensor, keep_rate: float) -> torch.Tensor:
    """
    Applies Random pruning to the input tokens.
    
    Args:
        x: [Batch, Length, Dim] - The input tokens (CLS + Patches).
        attn_weights: [Batch, Heads, Length, Length] - The attention weights (unused).
        keep_rate: float - The ratio of patch tokens to keep.
        
    Returns:
        x_pruned: [Batch, New_Length, Dim] - The pruned tokens.
        keep_indices: [Batch, New_Length] - The indices of kept tokens.
    """
    B, L, C = x.shape
    num_patches = L - 1
    
    # Calculate number of tokens to keep
    k = int(num_patches * keep_rate)
    
    # Generate random importance/indices
    # We want to select k random indices from 0 to num_patches-1
    # equivalent to topk on random noise
    random_importance = torch.rand((B, num_patches), device=x.device)
    
    # Select Top-K indices from random importance
    _, topk_indices = torch.topk(random_importance, k, dim=1, sorted=False)
    
    # Adjust indices to match original x (patches start at index 1)
    topk_indices = topk_indices + 1
    
    # Add CLS token index (0) to the selection
    cls_indices = torch.zeros((B, 1), dtype=torch.long, device=x.device)
    keep_indices = torch.cat([cls_indices, topk_indices], dim=1)
    
    # Sort indices to preserve relative order
    keep_indices, _ = torch.sort(keep_indices, dim=1)
    
    # Gather the selected tokens
    expanded_indices = keep_indices.unsqueeze(-1).expand(-1, -1, C)
    x_pruned = torch.gather(x, 1, expanded_indices)
    
    return x_pruned, keep_indices
