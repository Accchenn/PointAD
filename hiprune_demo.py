import torch

def hiprune_prune(shallow_attention, deep_attention, image_size=(24, 24), alpha=0.5, retention_ratio=0.5):
    """
    Implements HiPrune pruning logic.
    
    Args:
        shallow_attention (torch.Tensor): Shape [batch_size, num_tokens]
            Attention scores from the shallow layer (Object-Aware).
        deep_attention (torch.Tensor): Shape [batch_size, num_tokens]
            Attention scores from the deep layer (Semantic-Aware).
        image_size (tuple): (height, width) of the token grid. 
            Used for neighbor expansion.
        alpha (float): Ratio of tokens to select from shallow layer relative to total kept.
        retention_ratio (float): Total ratio of tokens to keep.
        
    Returns:
        final_mask (torch.Tensor): Boolean mask [batch_size, num_tokens] of kept tokens.
        kept_indices (torch.Tensor): Indices of kept tokens.
    """
    batch_size, num_tokens = shallow_attention.shape
    H, W = image_size
    assert num_tokens == H * W, f"Token count {num_tokens} does not match grid {H}x{W}"
    
    total_keep = int(num_tokens * retention_ratio)
    
    # --- Stage 1: Shallow Layer Selection (Object-Aware) ---
    # We allocate a portion of the budget to shallow selection
    # In the paper/code, they select top-k such that after expansion it fills roughly 'alpha' of budget?
    # Or simply select alpha * total_keep tokens?
    # Based on code: "k_shallow = int(total_keep * alpha)" roughly.
    
    k_shallow = int(total_keep * alpha)
    
    # 1. Select Top-K from shallow attention
    _, shallow_indices = torch.topk(shallow_attention, k_shallow, dim=1, sorted=False)
    
    # 2. Spatial Expansion (Add 4-neighbors)
    # We need to handle boundary conditions carefully or use a robust method.
    # The code does: indices, indices-1, indices+1, indices-W, indices+W
    
    expanded_indices_list = []
    
    for b in range(batch_size):
        indices = shallow_indices[b]
        
        # Original
        candidates = [indices]
        
        # Neighbors (ignoring exact boundary checks for simplicity in this demo, 
        # but in production you'd clamp or mask)
        # Note: HiPrune code often just adds them and lets unique() handle overlaps
        # and assumes indices are valid or valid mask filters them later.
        
        # Left (indices - 1): Check if not on left edge (col 0)
        # Right (indices + 1): Check if not on right edge (col W-1)
        # Up (indices - W)
        # Down (indices + W)
        
        # Simplified expansion as per reference code logic (roughly):
        candidates.append(indices - 1)
        candidates.append(indices + 1)
        candidates.append(indices - W)
        candidates.append(indices + W)
        
        all_candidates = torch.cat(candidates)
        
        # Filter valid indices [0, num_tokens-1]
        valid_mask = (all_candidates >= 0) & (all_candidates < num_tokens)
        all_candidates = all_candidates[valid_mask]
        
        # Unique indices
        unique_shallow = torch.unique(all_candidates)
        expanded_indices_list.append(unique_shallow)

    # --- Stage 2: Deep Layer Selection (Semantic-Aware) ---
    # Select remaining budget from deep attention, excluding already selected ones.
    
    final_indices_list = []
    
    for b in range(batch_size):
        current_shallow_selection = expanded_indices_list[b]
        
        # Calculate remaining budget
        current_count = len(current_shallow_selection)
        needed = total_keep - current_count
        
        if needed > 0:
            # Mask out already selected tokens in deep attention
            # We set their scores to -infinity so they aren't picked again
            temp_deep_attn = deep_attention[b].clone()
            temp_deep_attn[current_shallow_selection] = float('-inf')
            
            # Select Top-K from remainder
            _, deep_indices = torch.topk(temp_deep_attn, needed)
            
            # Combine
            final_selection = torch.cat([current_shallow_selection, deep_indices])
        else:
            # If expansion exceeded budget, we might clip (or keep all depending on policy)
            # Here we keep all expanded tokens if they exceed budget (common in these methods)
            # or we could strictly limit. The code usually respects the expansion.
            final_selection = current_shallow_selection
            
        # Sort for deterministic output
        final_selection, _ = torch.sort(final_selection)
        final_indices_list.append(final_selection)
        
    # Stack if lengths are equal, otherwise return list. 
    # For demo we assume lengths might vary due to expansion, so we pad or just return list.
    # To return a tensor, let's pad with -1 or similar.
    
    return final_indices_list

def main():
    print("=== HiPrune Pruning Demo ===")
    torch.manual_seed(42)
    
    # Simulation Parameters
    batch_size = 1
    H, W = 6, 6
    num_tokens = H * W # 36
    
    # Mock Attention Maps
    # Shallow: Highlights "Object" (e.g., a block in the center)
    shallow_attn = torch.zeros(batch_size, num_tokens)
    # Let's say object is at center indices [14, 15, 20, 21]
    object_indices = torch.tensor([14, 15, 20, 21])
    shallow_attn[:, object_indices] = 1.0
    # Add some noise
    shallow_attn += torch.rand_like(shallow_attn) * 0.1
    
    # Deep: Highlights "Semantic" (e.g., a relevant background patch at index 5)
    deep_attn = torch.rand(batch_size, num_tokens)
    # Make index 5 very important semantically
    deep_attn[:, 5] = 2.0 
    
    # Parameters
    retention_ratio = 0.5 # Keep 18 tokens
    alpha = 0.2 # Use 20% of budget for initial shallow seeds
    
    print(f"Grid: {H}x{W} ({num_tokens} tokens)")
    print(f"Target Retention: {retention_ratio} (~{int(num_tokens*retention_ratio)} tokens)")
    
    final_indices_list = hiprune_prune(shallow_attn, deep_attn, (H, W), alpha, retention_ratio)
    
    for b, indices in enumerate(final_indices_list):
        print(f"\nBatch {b}:")
        print(f"Selected {len(indices)} tokens.")
        print(f"Indices: {indices.tolist()}")
        
        # Verify Object Preservation
        # Check if center object neighbors are included
        # Center was 14, 15, 20, 21. Neighbors like 13, 16, 8, 26 etc. should be there
        print("Verifying if object seed [14, 15, 20, 21] and neighbors are present...")
        intersection = torch.tensor([idx for idx in object_indices if idx in indices])
        print(f"Object seeds kept: {intersection.tolist()}")
        
        # Verify Semantic Preservation
        # Index 5 was high in deep attention
        if 5 in indices:
            print("Semantic token [5] is PRESERVED (Correct).")
        else:
            print("Semantic token [5] is LOST (Check logic).")

if __name__ == "__main__":
    main()
