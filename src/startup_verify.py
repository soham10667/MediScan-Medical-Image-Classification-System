import os
import sys
import torch
import logging

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import BASE_DIR, DATASET_ROOT, MODELS_DIR, RESULTS_DIR
from src.json_loader import json_service

def verify_and_initialize_system():
    print("=" * 60)
    print("MediScan AI Startup & Resource Diagnostics")
    print("=" * 60)
    
    # 1. Directories Check
    required_dirs = [DATASET_ROOT, MODELS_DIR, RESULTS_DIR]
    for d in required_dirs:
        status = "EXISTS" if os.path.exists(d) else "MISSING (Will be created as needed)"
        print(f"Directory [{os.path.basename(d)}]: {status}")
        
    # 2. JSON Files Discovery
    print("\n--- Discovering JSON Resources ---")
    json_files = json_service.scan_all_json_files()
    for name in json_files.keys():
        print(f"✓ Found JSON Resource: {name}")
        
    # 3. Model Files Check
    print("\n--- Discovering Model Checkpoints ---")
    models = ["resnet50_best.pt", "best_resnet50.pt", "efficientnet_b0_best.pt", "best_efficientnet.pt"]
    for m in models:
        m_path = os.path.join(MODELS_DIR, m)
        if os.path.exists(m_path):
            size_mb = round(os.path.getsize(m_path) / (1024 * 1024), 2)
            print(f"✓ Trained Model Checkpoint: {m} ({size_mb} MB)")
            
    # 4. Dataset/Model Routing Checks
    ds_info = json_service.get_dataset_info()
    if ds_info:
        print(f"\n✓ Active Dataset: {ds_info.get('dataset_name', 'Kaggle Chest X-Ray')}")
        print(f"✓ Total Images: {ds_info.get('total_images', 'N/A')}")
        print(f"✓ Classes: {', '.join(ds_info.get('classes', []))}")
        
    print("=" * 60)
    print("Startup verification completed cleanly!")
    print("=" * 60)

if __name__ == "__main__":
    verify_and_initialize_system()
