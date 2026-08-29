import streamlit as st
import os
import sys
import json
import pandas as pd

# Add root directory to sys.path so 'app' is recognized as a package module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.components.styles import apply_custom_styles
from app.components.sidebar import render_sidebar
from src.json_loader import json_service
from src.startup_verify import verify_and_initialize_system

st.set_page_config(page_title="MediScan - Home", page_icon="🏥", layout="wide")
apply_custom_styles()
render_sidebar()

# Run non-blocking startup check once per session
if "startup_verified" not in st.session_state:
    try:
        verify_and_initialize_system()
    except Exception:
        pass
    st.session_state.startup_verified = True

st.title("🩺 MediScan — AI-Powered Medical Image Classification")
st.markdown("### Deep Learning System with Grad-CAM Explainability")

m = json_service.get_model_metrics("resnet50")
acc_val = m.get("accuracy")
acc_str = f"{acc_val*100:.1f}%" if acc_val is not None else "N/A"
f1_val = m.get("f1_score")
f1_str = f"{f1_val:.3f}" if f1_val is not None else "N/A"
auc_val = m.get("roc_auc")
auc_str = f"{auc_val:.3f}" if auc_val is not None else "N/A"
inf_val = m.get("inference_time_sec")
inf_str = f"{inf_val:.2f}s" if inf_val is not None else "N/A"

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
        <div class="med-card">
            <div class="med-metric-title">Model Accuracy</div>
            <div class="med-metric-value">{acc_str}</div>
            <span class="badge-success">ResNet50 Backbone</span>
        </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
        <div class="med-card">
            <div class="med-metric-title">F1 Score</div>
            <div class="med-metric-value">{f1_str}</div>
            <span class="badge-success">Weighted Avg</span>
        </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
        <div class="med-card">
            <div class="med-metric-title">ROC-AUC</div>
            <div class="med-metric-value">{auc_str}</div>
            <span class="badge-warning">Test Performance</span>
        </div>
    """, unsafe_allow_html=True)
with col4:
    st.markdown(f"""
        <div class="med-card">
            <div class="med-metric-title">Avg Inference Time</div>
            <div class="med-metric-value">{inf_str}</div>
            <span class="badge-success">Real-Time Evaluation</span>
        </div>
    """, unsafe_allow_html=True)

st.markdown("""
    <div class="disclaimer-box">
        <strong>⚠️ Clinical Disclaimer:</strong> This application is an educational and research prototype developed as a Machine Learning internship project. 
        It is NOT intended for professional medical diagnosis or clinical decision-making.
    </div>
""", unsafe_allow_html=True)

st.markdown("---")
st.subheader("💡 How MediScan Works")

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.info("**1. Upload Image**\n\nUpload DICOM, PNG, or JPG medical image.")
with c2:
    st.info("**2. Preprocessing**\n\nResize (224x224) & normalize channels.")
with c3:
    st.info("**3. Deep Learning**\n\nResNet50 / EfficientNet classification.")
with c4:
    st.info("**4. Prediction**\n\nSoftmax probability output & confidence score.")
with c5:
    st.info("**5. Grad-CAM**\n\nVisual explanation highlight heatmap.")

st.markdown("---")
st.subheader("📊 Dataset & Model Specification")

dataset_info_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/dataset_info.json"))
ds_name = "Kaggle Chest X-Ray (Pneumonia) Dataset"
total_img_count = "5,856"
classes_str = "NORMAL vs PNEUMONIA"

if os.path.exists(dataset_info_file):
    with open(dataset_info_file, "r") as f:
        ds_data = json.load(f)
        ds_name = ds_data.get("dataset_name", ds_name)
        total_img_count = f"{ds_data.get('total_images', 5856):,}"
        classes_str = " vs ".join(ds_data.get("classes", ["NORMAL", "PNEUMONIA"]))

st.markdown(f"""
- **Primary Dataset:** {ds_name}
- **Supported Formats:** JPEG, JPG, PNG, DICOM (`pydicom` converted)
- **Input Image:** Chest X-Ray image (Resized to 224x224 RGB)
- **Output Classes:** **{classes_str}**
- **Total Images:** {total_img_count}
- **Explainability:** Dynamic Grad-CAM Visual Heatmap Overlay
- **Model Architectures:** Transfer Learning with ResNet50 & EfficientNet-B0
""")
