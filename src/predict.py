import os
import torch
from src.model import get_model
from src.preprocessing import preprocess_image
from src.gradcam import GradCAM, overlay_heatmap
import time

CLASSES = ["Normal", "Pneumonia"]

class MediScanPredictor:
    def __init__(self, model_path, architecture="resnet50", device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.architecture = architecture
        self.model = get_model(architecture=architecture, num_classes=len(CLASSES), pretrained=False)
        
        if not os.path.exists(model_path):
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            alt_path = os.path.join(project_root, model_path)
            if os.path.exists(alt_path):
                model_path = alt_path

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        # Target layer for Grad-CAM
        if architecture.lower() == "resnet50":
            self.target_layer = self.model.resnet.layer4[-1]
        else:
            self.target_layer = self.model.effnet.features[-1]
            
        self.grad_cam = GradCAM(self.model, self.target_layer)

    def predict(self, image_input):
        start_time = time.time()
        orig_img, tensor = preprocess_image(image_input)
        tensor = tensor.to(self.device)
        
        # Step 1: Pure forward inference without requiring gradients
        with torch.no_grad():
            outputs = self.model(tensor)
            if outputs is None:
                raise RuntimeError("Model forward pass returned None")
            probs_tensor = torch.softmax(outputs, dim=1)
            target_class = torch.argmax(probs_tensor, dim=1).item()
            probs = probs_tensor[0].detach().cpu().numpy()

        inference_time = time.time() - start_time
        predicted_class = CLASSES[target_class]
        confidence = float(probs[target_class])
        predictions = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
        
        # Step 2: Separate Grad-CAM generation (with gradients enabled)
        heatmap_img, overlay_img = None, None
        try:
            cam_map, _, _ = self.grad_cam.generate(tensor, target_class=target_class)
            heatmap_img, overlay_img = overlay_heatmap(orig_img, cam_map)
        except Exception as e:
            print(f"Warning: Grad-CAM generation failed: {e}")
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "predictions": predictions,
            "inference_time": inference_time,
            "original_image": orig_img,
            "heatmap": heatmap_img,
            "overlay": overlay_img
        }
