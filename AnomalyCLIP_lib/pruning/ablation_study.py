import torch
import sys
import os
import time
from tabulate import tabulate

# Add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import AnomalyCLIP_lib

def run_ablation_study():
    print("Initializing Model for Ablation Study...")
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
    
    # Warm-up
    print("Warming up...")
    for _ in range(5):
        with torch.no_grad():
            model.encode_image(dummy_image)
    
    # Settings
    trigger_layer = 10
    keep_rate = 0.5
    
    methods = ['fastv', 'random']
    results = []
    
    print(f"\nRunning Comparison (Trigger Layer: {trigger_layer}, Keep Rate: {keep_rate})")
    
    for method in methods:
        pruning_config = {
            'method': method,
            'trigger_layer': trigger_layer,
            'keep_rate': keep_rate
        }
        
        times = []
        # Run multiple times for stability
        for _ in range(20):
            with torch.no_grad():
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                
                features = model.encode_image(dummy_image, pruning_config=pruning_config)
                
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
        
        avg_time = sum(times) / len(times)
        results.append([method, features.shape, f"{avg_time:.2f} ms"])

    print("\n=== Ablation Study Results ===")
    print(tabulate(results, headers=["Method", "Output Shape", "Avg Inference Time"], tablefmt="grid"))

if __name__ == "__main__":
    run_ablation_study()
