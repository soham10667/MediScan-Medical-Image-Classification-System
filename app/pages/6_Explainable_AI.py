import streamlit as st
import os
import sys
import json
from PIL import Image

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.components.styles import apply_custom_styles
from app.components.sidebar import render_sidebar
from src.prediction_store import load_prediction_history

st.set_page_config(page_title="MediScan - Explainable AI", page_icon="🔍", layout="wide")
apply_custom_styles()
render_sidebar()

st.title("🔍 Explainable AI — Grad-CAM Heatmap Viewer")
st.markdown("##### Grad-CAM highlights regions in the medical image that contributed most strongly to the model's classification.")

st.info("💡 **Visual Key:** Red/yellow regions indicate image areas with the strongest influence on the AI prediction.")

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
metadata_path = os.path.join(base_dir, "outputs/gradcam/gallery_metadata.json")
gradcam_dir = os.path.join(base_dir, "outputs/gradcam")

# 1. Load dataset gallery samples
dataset_samples = []
if not os.path.exists(metadata_path):
    try:
        from src.generate_gallery_cache import generate_gradcam_gallery_cache
        generate_gradcam_gallery_cache()
    except Exception as e:
        st.warning(f"Grad-CAM cache generation pending: {str(e)}")

if os.path.exists(metadata_path):
    with open(metadata_path, "r") as f:
        dataset_samples = json.load(f)

# 2. Load user upload prediction history
user_history = load_prediction_history()
user_upload_samples = []
for u in user_history:
    grad_p = u.get("gradcam_path") or u.get("heatmap_path")
    if grad_p and os.path.exists(grad_p):
        act_cls = u.get("actual_class", "Unknown")
        if not act_cls or act_cls == "Unknown":
            status = "Ground Truth Not Available"
            is_correct = None
        else:
            is_correct = (u["actual_class"].upper() == u["predicted_class"].upper())
            status = "Correct Prediction" if is_correct else "Incorrect Prediction"
            
        user_upload_samples.append({
            "sample_id": f"upload_{u['timestamp']}",
            "sample_name": f"User Upload: {u['filename']} ({u['predicted_class']})",
            "actual_class": act_cls if act_cls else "Unknown",
            "predicted_class": u["predicted_class"].upper(),
            "confidence": u["confidence"],
            "status": status,
            "is_correct": is_correct,
            "original_path": u.get("image_path"),
            "heatmap_path": u.get("heatmap_path"),
            "overlay_path": u.get("gradcam_path"),
            "is_user_upload": True
        })

# Format dataset samples to match schema
formatted_dataset_samples = []
for s in dataset_samples:
    is_corr = (s["status"] == "Correct Prediction")
    formatted_dataset_samples.append({
        "sample_id": s["sample_id"],
        "sample_name": s["sample_name"],
        "actual_class": s["actual_class"],
        "predicted_class": s["predicted_class"],
        "confidence": s["confidence"],
        "status": s["status"],
        "is_correct": is_corr,
        "original_path": os.path.join(gradcam_dir, s["original"]),
        "heatmap_path": os.path.join(gradcam_dir, s["heatmap"]),
        "overlay_path": os.path.join(gradcam_dir, s["overlay"]),
        "is_user_upload": False
    })

all_gallery_samples = formatted_dataset_samples + user_upload_samples

if not all_gallery_samples:
    st.warning("⚠️ Grad-CAM gallery samples unavailable. Please run `python src/generate_gallery_cache.py` or analyze an image on the Classification page.")
    st.stop()

# Filtering Section
st.markdown("---")
st.subheader("🖼️ Interactive Grad-CAM Gallery")

filter_col1, filter_col2 = st.columns([1, 2])
with filter_col1:
    filter_option = st.selectbox(
        "Filter Samples",
        ["All Predictions", "Correct Predictions", "Incorrect Predictions", "Unlabeled / User Uploads", "NORMAL", "PNEUMONIA"]
    )

filtered_samples = all_gallery_samples
if filter_option == "Correct Predictions":
    filtered_samples = [s for s in all_gallery_samples if s["is_correct"] is True]
elif filter_option == "Incorrect Predictions":
    filtered_samples = [s for s in all_gallery_samples if s["is_correct"] is False]
elif filter_option == "Unlabeled / User Uploads":
    filtered_samples = [s for s in all_gallery_samples if s["actual_class"] in ["Unknown", "N/A"] or s["is_user_upload"]]
elif filter_option in ["NORMAL", "PNEUMONIA"]:
    filtered_samples = [s for s in all_gallery_samples if s["actual_class"] == filter_option]

if not filtered_samples:
    st.info("No sample images match the selected filter criteria.")
    st.stop()

sample_names = [s["sample_name"] for s in filtered_samples]
with filter_col2:
    selected_sample_name = st.selectbox("Select Sample Image", sample_names)

selected_sample = next(s for s in filtered_samples if s["sample_name"] == selected_sample_name)

# 3-Column Gallery View
col1, col2, col3 = st.columns(3)

orig_p = selected_sample["original_path"]
heatmap_p = selected_sample["heatmap_path"]
overlay_p = selected_sample["overlay_path"]

with col1:
    st.caption("1. Original Chest X-Ray")
    if orig_p and os.path.exists(orig_p):
        st.image(Image.open(orig_p), use_container_width=True)
    else:
        st.warning("Original image unavailable")

with col2:
    st.caption("2. Grad-CAM Heatmap")
    if heatmap_p and os.path.exists(heatmap_p):
        st.image(Image.open(heatmap_p), use_container_width=True)
    elif overlay_p and os.path.exists(overlay_p):
        # Generate standalone heatmap image if missing
        st.image(Image.open(overlay_p), use_container_width=True)
    else:
        st.warning("Grad-CAM heatmap could not be generated for this image.")

with col3:
    st.caption("3. Grad-CAM Overlay Visual")
    if overlay_p and os.path.exists(overlay_p):
        st.image(Image.open(overlay_p), use_container_width=True)
    else:
        st.warning("Overlay unavailable")

# Metadata Display Footer
st.markdown("---")
m_col1, m_col2, m_col3, m_col4 = st.columns(4)

actual_display = selected_sample["actual_class"] if selected_sample["actual_class"] not in [None, ""] else "Unknown / N/A"

with m_col1:
    st.markdown(f"**Actual Class:** `{actual_display}`")
with m_col2:
    st.markdown(f"**Predicted Class:** `{selected_sample['predicted_class']}`")
with m_col3:
    st.markdown(f"**Confidence:** `{selected_sample['confidence']:.2f}%`")
with m_col4:
    if selected_sample["is_correct"] is True:
        st.markdown("<span class='badge-success'>✓ Correct Prediction</span>", unsafe_allow_html=True)
    elif selected_sample["is_correct"] is False:
        st.markdown("<span class='badge-danger'>⚠️ Incorrect Prediction</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge-warning'>ℹ️ Ground Truth Not Available</span>", unsafe_allow_html=True)
