import torch
import sys
import os

# Add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import AnomalyCLIP_lib

def usage_example():
    print("Initializing Model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model via lib: {e}")
        return

    # Dummy Input (Batch size 1, 336px image)
    dummy_image = torch.randn(1, 3, 336, 336).to(device)
    
    # 1. Standard Inference
    print("\n--- Standard Inference ---")
    with torch.no_grad():
        features_std = model.encode_image(dummy_image)
    print(f"Standard output shape: {features_std.shape}") 

    # 2. FastV Pruning
    print("\n--- FastV Pruning ---")
    # Configuration: Prune at layer 10, keep 50% tokens
    pruning_config_fastv = {
        'method': 'fastv',
        'trigger_layer': 10, 
        'keep_rate': 0.5
    }
    
    with torch.no_grad():
        features_fastv = model.encode_image(dummy_image, pruning_config=pruning_config_fastv)
        print(f"FastV output shape: {features_fastv.shape}")
        # Expected: [1, 289, 768] (576*0.5 + 1)

    # 3. HiPrune Pruning
    print("\n--- HiPrune Pruning ---")
    # Configuration: Prune at layer 10, keep 50%, shallow layer 2, 20% shallow budget
    pruning_config_hiprune = {
        'method': 'hiprune',
        'trigger_layer': 10,
        'shallow_layer': 2,
        'keep_rate': 0.5,
        'alpha': 0.2,
        'grid_size': (24, 24) # 336 / 14 = 24
    }
    
    with torch.no_grad():
        features_hiprune = model.encode_image(dummy_image, pruning_config=pruning_config_hiprune)
        print(f"HiPrune output shape: {features_hiprune.shape}")

    # 4. Random Pruning
    print("\n--- Random Pruning ---")
    # Configuration: Prune at layer 10, keep 50% tokens
    pruning_config_random = {
        'method': 'random',
        'trigger_layer': 10,
        'keep_rate': 0.5
    }
    
    with torch.no_grad():
        features_random = model.encode_image(dummy_image, pruning_config=pruning_config_random)
        print(f"Random output shape: {features_random.shape}")

if __name__ == "__main__":
    usage_example()
