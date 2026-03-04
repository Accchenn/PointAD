import torch

def fastv_prune(hidden_states, attention_scores, keep_rate=0.5):
    """
    Implements FastV pruning logic.
    
    Args:
        hidden_states (torch.Tensor): Shape [batch_size, seq_len, hidden_dim]
            The visual tokens to be pruned.
        attention_scores (torch.Tensor): Shape [batch_size, num_heads, seq_len, seq_len]
            The attention weights from the aggregation layer.
        keep_rate (float): The percentage of tokens to keep (0.0 to 1.0).
        
    Returns:
        pruned_hidden_states (torch.Tensor): The pruned tokens.
        keep_indices (torch.Tensor): The indices of tokens kept.
    """
    batch_size, num_heads, seq_len, _ = attention_scores.shape
    
    # FastV Logic:
    # 1. Use the attention of the last token (usually system prompt or instruction end) 
    #    towards all other tokens as the importance score.
    #    We average across all attention heads.
    #    Shape: [batch_size, seq_len]
    #    Note: In real FastV, we look at attention[..., -1, :] (last token attending to others)
    #    or attention[..., query_idx, key_idxs]
    
    # Assuming the last token in the sequence is the "anchor" token (e.g. prompt end)
    # evaluating the importance of all previous tokens.
    last_token_attention = attention_scores[:, :, -1, :]  # [batch_size, num_heads, seq_len]
    importance_score = last_token_attention.mean(dim=1)   # [batch_size, seq_len]
    
    # We usually don't prune the last token itself as it's the anchor
    # But for this demo, we'll rank all tokens based on this score.
    
    # 2. Calculate number of tokens to keep
    k = int(seq_len * keep_rate)
    
    # 3. Get Top-K indices
    # We verify the importance of the first seq_len tokens
    top_k_scores, top_k_indices = torch.topk(importance_score, k, dim=1, sorted=False)
    
    # 4. Sort indices to maintain relative order (optional but recommended for sequence models)
    top_k_indices, _ = torch.sort(top_k_indices, dim=1)
    
    # 5. Gather the kept tokens
    # hidden_states: [batch_size, seq_len, hidden_dim]
    # top_k_indices: [batch_size, k] -> expand to [batch_size, k, hidden_dim]
    
    expanded_indices = top_k_indices.unsqueeze(-1).expand(-1, -1, hidden_states.size(-1))
    pruned_hidden_states = torch.gather(hidden_states, 1, expanded_indices)
    
    return pruned_hidden_states, top_k_indices

def main():
    print("=== FastV Pruning Demo ===")
    torch.manual_seed(42)
    
    # Simulation Parameters
    batch_size = 1
    seq_len = 10  # 10 visual tokens
    hidden_dim = 16
    num_heads = 4
    keep_rate = 0.5 # Keep 50%
    
    # Mock Hidden States (Visual Tokens)
    hidden_states = torch.randn(batch_size, seq_len, hidden_dim)
    print(f"Original Hidden States Shape: {hidden_states.shape}")
    
    # Mock Attention Scores (random for demo)
    # In reality, this comes from the specific 'fast_v_agg_layer'
    attention_scores = torch.rand(batch_size, num_heads, seq_len, seq_len)
    
    # Apply Pruning
    pruned_states, kept_indices = fastv_prune(hidden_states, attention_scores, keep_rate)
    
    print(f"\nPruning with keep_rate={keep_rate} (Top-{int(seq_len*keep_rate)} tokens)")
    print(f"Kept Indices: {kept_indices.tolist()}")
    print(f"Pruned Hidden States Shape: {pruned_states.shape}")
    
    # Verification: Check if the kept tokens match the highest attention scores
    # Re-calculate scores to verify
    last_token_attn = attention_scores[:, :, -1, :].mean(dim=1)
    print(f"\nAttention Scores (Avg over heads): \n{last_token_attn.tolist()}")
    
    # Check specific values
    for b in range(batch_size):
        indices = kept_indices[b]
        kept_scores = last_token_attn[b, indices]
        print(f"Scores of kept tokens: {kept_scores.tolist()}")
        
        # Verify min kept score >= max dropped score (roughly)
        all_indices = torch.arange(seq_len)
        mask = torch.ones(seq_len, dtype=torch.bool)
        mask[indices] = False
        dropped_indices = all_indices[mask]
        dropped_scores = last_token_attn[b, dropped_indices]
        
        if len(dropped_scores) > 0:
             print(f"Max score of dropped tokens: {dropped_scores.max().item():.4f}")
             print(f"Min score of kept tokens:    {kept_scores.min().item():.4f}")
             if kept_scores.min() >= dropped_scores.max():
                 print("Verification PASSED: Kept tokens have higher attention.")
             else:
                 print("Verification FAILED.")

if __name__ == "__main__":
    main()
