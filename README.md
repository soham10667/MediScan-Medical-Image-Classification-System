# 🩺 MediScan — Medical Image Classification System

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue.svg)](https://mlflow.org/)

MediScan is a complete end-to-end Machine Learning / Deep Learning system for medical image classification (Chest X-Ray / Skin Lesions) featuring transfer learning with **ResNet50** and **EfficientNet-B0**, comprehensive model evaluation, **Grad-CAM explainability heatmaps**, **MLflow experiment tracking**, and a feature-packed Streamlit web application.

Designed for a **15-Day Machine Learning Internship Project**.

---

## 🌟 Key Features

1. **Dual Deep Learning Architectures:** Pre-trained ResNet50 & EfficientNet-B0 with custom classification heads.
2. **Grad-CAM Visual Explainability:** Heatmap overlays showing image regions influencing predictions.
3. **8+ Page Streamlit Web Application:**
   - **Dashboard:** Overview stats, model accuracy, and workflow pipeline.
   - **Classification:** Single image upload (PNG, JPG, DICOM support) with real-time prediction and Grad-CAM overlay.
   - **Batch Prediction:** Upload multiple images and download results as CSV.
   - **Model Performance:** Confusion Matrix, ROC-AUC curves, precision, recall, and F1 scores.
   - **Model Comparison:** ResNet50 vs EfficientNet-B0 side-by-side comparison.
   - **Explainable AI:** Dedicated Grad-CAM visual gallery.
   - **Experiment History:** MLflow hyperparameter tracking logs.
   - **Failure Analysis:** Diagnostic breakdown of misclassified cases.
   - **Model Card & Ethics:** Comprehensive technical documentation & clinical disclaimer.
4. **Complete ML Pipeline:** Data loading, data augmentation, PyTorch Dataset/DataLoader, learning-rate scheduler, early stopping, and saved checkpoints.

---

## 📁 Folder Structure

```
mediscan/
├── app/
│   ├── app.py                      # Multi-page Streamlit entrypoint
│   ├── pages/                      # 8 individual page modules
│   └── components/                 # Reusable UI styles & sidebar components
├── src/
│   ├── dataset.py                  # PyTorch Dataset class
│   ├── preprocessing.py            # Image & DICOM processing
│   ├── augmentation.py             # Conservative medical augmentations
│   ├── model.py                    # ResNet50 & EfficientNet PyTorch modules
│   ├── train.py                    # Training script with MLflow logging
│   ├── evaluate.py                 # Evaluation metrics & curve generation
│   ├── predict.py                  # Inference pipeline
│   ├── gradcam.py                  # PyTorch Grad-CAM visualizer
│   └── utils.py                    # Data generation & setup helpers
├── models/
│   ├── best_resnet50.pt
│   └── best_efficientnet.pt
├── outputs/                        # Evaluation plots & Grad-CAM samples
├── requirements.txt
├── README.md
└── model_card.md
```

---

## 🚀 Quick Start Guide

### 1. Installation
Clone the repository and install requirements:
```bash
pip install -r requirements.txt
```

### 2. Generate Demo Data & Model Weights
Run the initialization utility to set up sample data, evaluation metrics, and PyTorch model checkpoints:
```bash
python src/utils.py
```

### 3. Run Web Application
Launch the Streamlit web application:
```bash
streamlit run app/app.py
```

---

## 🏋️ Model Training

To train the ResNet50 or EfficientNet-B0 models on your dataset:
```bash
python src/train.py
```
This logs hyperparameters, epoch losses, accuracy, and model artifacts directly into MLflow (`mlruns/`).

---

## ⚠️ Clinical Disclaimer

MediScan is an educational and research prototype. The system is NOT a medical device and must NOT be used for clinical diagnosis or decision-making.
