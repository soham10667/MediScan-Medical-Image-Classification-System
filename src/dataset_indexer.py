import os
import json
import hashlib
from config import DATASET_ROOT, RESULTS_DIR

VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png')

def calculate_sha256(file_path_or_bytes):
    hasher = hashlib.sha256()
    if isinstance(file_path_or_bytes, bytes):
        hasher.update(file_path_or_bytes)
    else:
        with open(file_path_or_bytes, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
    return hasher.hexdigest()

def build_dataset_index():
    print("=" * 50)
    print("Building Dataset SHA-256 Image Index...")
    print("=" * 50)
    
    index_file = os.path.join(RESULTS_DIR, "dataset_image_index.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    dataset_index = {}
    splits = ["train", "val", "test"]
    total_indexed = 0
    
    for split in splits:
        split_dir = os.path.join(DATASET_ROOT, split)
        if not os.path.exists(split_dir):
            continue
            
        for cls in os.listdir(split_dir):
            cls_dir = os.path.join(split_dir, cls)
            if os.path.isdir(cls_dir) and not cls.startswith('.'):
                cls_name = cls.upper()
                for img_name in os.listdir(cls_dir):
                    if img_name.lower().endswith(VALID_EXTENSIONS) and not img_name.startswith('.'):
                        full_path = os.path.join(cls_dir, img_name)
                        rel_path = os.path.relpath(full_path, DATASET_ROOT)
                        sha256_hash = calculate_sha256(full_path)
                        
                        dataset_index[sha256_hash] = {
                            "filename": img_name,
                            "relative_path": rel_path.replace("\\", "/"),
                            "class": cls_name,
                            "split": split,
                            "sha256": sha256_hash
                        }
                        total_indexed += 1
                        
    with open(index_file, "w") as f:
        json.dump(dataset_index, f, indent=4)
        
    print(f"Indexed {total_indexed} dataset images into {index_file}")
    return dataset_index

def match_image_hash(image_bytes_or_path):
    index_file = os.path.join(RESULTS_DIR, "dataset_image_index.json")
    if not os.path.exists(index_file):
        build_dataset_index()
        
    if not os.path.exists(index_file):
        return None
        
    with open(index_file, "r") as f:
        dataset_index = json.load(f)
        
    sha256_hash = calculate_sha256(image_bytes_or_path)
    return dataset_index.get(sha256_hash, None)

if __name__ == "__main__":
    build_dataset_index()
