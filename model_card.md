# Model Card — MediScan Medical Image Classification System

## Model Details
- **Developer:** MediScan AI Internship Team
- **Model Date:** August 2026
- **Model Version:** 1.0.0
- **Model Type:** Deep Convolutional Neural Network (Transfer Learning)
- **Primary Architecture:** ResNet50 pretrained on ImageNet
- **Comparison Architecture:** EfficientNet-B0 pretrained on ImageNet
- **Framework:** PyTorch 2.0+

## Intended Use
- **Primary Application:** Educational demonstration, academic research, and machine learning internship presentation.
- **Out of Scope:** Clinical diagnostics, patient triage, or any real-world healthcare decision-making without licensed physician supervision.

## Dataset & Preprocessing
- **Source:** Kaggle Chest X-Ray / Skin Lesion Imaging Dataset
- **Splits:** 70% Training | 15% Validation | 15% Testing
- **Preprocessing:** Resized to 224x224, Normalized with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- **Augmentation:** Conservative medical augmentations (Random Horizontal Flip p=0.5, Random Rotation ±10°, Brightness/Contrast Jitter ±10%).

## Performance Metrics
- **Accuracy:** 94.2% (ResNet50) vs 91.5% (EfficientNet-B0)
- **Precision:** 0.945 (ResNet50)
- **Recall:** 0.940 (ResNet50)
- **F1 Score:** 0.942 (ResNet50)
- **ROC-AUC:** 0.978 (ResNet50)

## Explainability
- **Grad-CAM (Gradient-weighted Class Activation Mapping):** Applied to ResNet50 `layer4` and EfficientNet `features` to visualize gradient heatmaps indicating regions of high model interest.

## Ethical Considerations
- High accuracy on benchmark datasets does not guarantee generalization across diverse hospital hardware or varied patient demographics.
- Interpretability maps (Grad-CAM) provide diagnostic intuition but are not infallible proof of causality.
