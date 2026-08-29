import os
import sys
import json
import torch
import numpy as np
from PIL import Image

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import DATASET_ROOT, MODEL_PATHS, OUTPUTS_DIR, CLASS_MAPPING_FILE
from src.predict import MediScanPredictor

def generate_gradcam_gallery_cache():
    print("=" * 50)
    print("Generating Grad-CAM Explainability Gallery Cache...")
    print("=" * 50)
    
    gradcam_output_dir = os.path.join(OUTPUTS_DIR, "gradcam")
    os.makedirs(gradcam_output_dir, exist_ok=True)
    
    # Load model predictor
    model_path = MODEL_PATHS["resnet50"]
    if not os.path.exists(model_path):
        model_path = os.path.join(os.path.dirname(__file__), "models", "best_resnet50.pt")
        
    predictor = MediScanPredictor(model_path, architecture="resnet50")
    
    test_dir = os.path.join(DATASET_ROOT, "test")
    if not os.path.exists(test_dir):
        test_dir = os.path.join(DATASET_ROOT, "val")
        
    samples_data = []
    
    # Collect 5 Normal and 5 Pneumonia test images
    classes = ["Normal", "Pneumonia"]
    selected_images = []
    
    for cls in classes:
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.exists(cls_dir):
            # Try uppercase
            cls_dir = os.path.join(test_dir, cls.upper())
            
        if os.path.exists(cls_dir):
            files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('.')]
            for f in files[:5]:
                selected_images.append((os.path.join(cls_dir, f), cls.upper()))
                
    metadata = []
    
    for idx, (img_path, actual_class) in enumerate(selected_images):
        sample_id = idx + 1
        orig_fname = f"sample_{sample_id:02d}_original.jpg"
        heatmap_fname = f"sample_{sample_id:02d}_heatmap.jpg"
        overlay_fname = f"sample_{sample_id:02d}_overlay.jpg"
        
        orig_save_path = os.path.join(gradcam_output_dir, orig_fname)
        heatmap_save_path = os.path.join(gradcam_output_dir, heatmap_fname)
        overlay_save_path = os.path.join(gradcam_output_dir, overlay_fname)
        
        # Run real prediction and Grad-CAM
        image = Image.open(img_path).convert('RGB')
        image.save(orig_save_path)
        
        res = predictor.predict(image)
        
        if res["heatmap"] is not None:
            res["heatmap"].save(heatmap_save_path)
        else:
            image.save(heatmap_save_path)
            
        if res["overlay"] is not None:
            res["overlay"].save(overlay_save_path)
        else:
            image.save(overlay_save_path)
            
        pred_class = res["predicted_class"].upper()
        confidence = round(res["confidence"] * 100, 2)
        
        is_correct = (pred_class == actual_class)
        status_str = "Correct Prediction" if is_correct else "Incorrect Prediction"
        
        entry = {
            "sample_id": sample_id,
            "sample_name": f"Sample #{sample_id} ({actual_class})",
            "actual_class": actual_class,
            "predicted_class": pred_class,
            "confidence": confidence,
            "status": status_str,
            "original": orig_fname,
            "heatmap": heatmap_fname,
            "overlay": overlay_fname
        }
        metadata.append(entry)
        print(f"Processed Sample #{sample_id}: Actual={actual_class} | Pred={pred_class} ({confidence}%) -> {status_str}")

    metadata_path = os.path.join(gradcam_output_dir, "gallery_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\n✅ Grad-CAM gallery cache created successfully in {gradcam_output_dir}!")

if __name__ == "__main__":
    generate_gradcam_gallery_cache()
