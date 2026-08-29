import os
import sys
import json

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from config import DATASET_ROOT, RESULTS_DIR, CLASS_MAPPING_FILE, DATASET_INFO_FILE
from src.dataset_indexer import build_dataset_index

VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png')

def setup_and_validate_dataset():
    print("=" * 50)
    print("MediScan Dataset Setup & Validation")
    print("=" * 50)
    print(f"Dataset root detected: {DATASET_ROOT}")
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    splits = ["train", "val", "test"]
    dataset_info = {
        "dataset_name": "Kaggle Chest X-Ray (Pneumonia)",
        "dataset_root": DATASET_ROOT,
        "splits": {},
        "total_images": 0,
        "classes": []
    }
    
    classes_found = set()
    
    for split in splits:
        split_dir = os.path.join(DATASET_ROOT, split)
        if not os.path.exists(split_dir):
            raise FileNotFoundError(f"Dataset setup failed: {split} folder not found at {split_dir}")
            
        split_stats = {}
        split_total = 0
        
        for cls in os.listdir(split_dir):
            cls_dir = os.path.join(split_dir, cls)
            if os.path.isdir(cls_dir) and not cls.startswith('.'):
                classes_found.add(cls)
                valid_images = [
                    f for f in os.listdir(cls_dir)
                    if f.lower().endswith(VALID_EXTENSIONS) and not f.startswith('.')
                ]
                split_stats[cls] = len(valid_images)
                split_total += len(valid_images)
                
        dataset_info["splits"][split] = {
            "counts": split_stats,
            "total": split_total
        }
        dataset_info["total_images"] += split_total
        
    classes_list = sorted(list(classes_found))
    dataset_info["classes"] = classes_list
    
    # Save class_mapping.json
    class_mapping = {cls_name: i for i, cls_name in enumerate(classes_list)}
    with open(CLASS_MAPPING_FILE, "w") as f:
        json.dump(class_mapping, f, indent=4)
        
    # Save dataset_info.json
    with open(DATASET_INFO_FILE, "w") as f:
        json.dump(dataset_info, f, indent=4)
        
    # Build SHA-256 dataset image index
    build_dataset_index()
    
    print("\nDataset setup completed successfully!")
    print(f"Classes: {', '.join(classes_list)}")
    for split in splits:
        print(f"\n{split.capitalize()} Set:")
        for cls, count in dataset_info["splits"][split]["counts"].items():
            print(f"  {cls}: {count}")
        print(f"  Total: {dataset_info['splits'][split]['total']}")
        
    print(f"\nTotal Images across all splits: {dataset_info['total_images']}")
    print(f"Configuration saved to:\n  - {CLASS_MAPPING_FILE}\n  - {DATASET_INFO_FILE}")
    print("=" * 50)
    return dataset_info

if __name__ == "__main__":
    setup_and_validate_dataset()
