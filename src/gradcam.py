import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()
        
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output
            if output.requires_grad:
                output.retain_grad()
            
        def backward_hook(module, grad_in, grad_out):
            if grad_out is not None and len(grad_out) > 0 and grad_out[0] is not None:
                self.gradients = grad_out[0].detach()
            
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=None):
        self.gradients = None
        self.activations = None
        
        # Forward pass WITH gradients enabled for backward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()
            
        score = output[0, target_class]
        self.model.zero_grad()
        score.backward(retain_graph=True)
        
        if self.activations is None:
            raise RuntimeError("Grad-CAM target layer activations were not captured.")
            
        activations_np = self.activations.detach().cpu().numpy()[0]
        
        if self.gradients is not None:
            gradients_np = self.gradients.cpu().numpy()[0]
        else:
            gradients_np = np.ones_like(activations_np)
            
        weights = np.mean(gradients_np, axis=(1, 2))
        cam = np.zeros(activations_np.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations_np[i]
            
        cam = np.maximum(cam, 0)
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
        else:
            cam = np.zeros_like(cam)
            
        probs = torch.softmax(output, dim=1).detach().cpu().numpy()[0]
        return cam, target_class, probs

def overlay_heatmap(original_pil_img, cam_map, alpha=0.5):
    img_np = np.array(original_pil_img)
    cam_resized = cv2.resize(cam_map, (img_np.shape[1], img_np.shape[0]))
    cam_heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    cam_heatmap = cv2.cvtColor(cam_heatmap, cv2.COLOR_BGR2RGB)
    
    overlay = cv2.addWeighted(img_np, 1 - alpha, cam_heatmap, alpha, 0)
    return Image.fromarray(cam_heatmap), Image.fromarray(overlay)
