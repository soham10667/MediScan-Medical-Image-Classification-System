import streamlit as st
import os
import sys
import json
from datetime import datetime
from PIL import Image

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.components.styles import apply_custom_styles
from app.components.sidebar import render_sidebar
from src.predict import MediScanPredictor
from src.preprocessing import read_dicom_file
from src.prediction_store import save_prediction
from src.dataset_indexer import match_image_hash

st.set_page_config(page_title="MediScan - Image Classification", page_icon="🔬", layout="wide")
apply_custom_styles()
render_sidebar()

st.title("🔬 Medical Image Classification & Grad-CAM Analysis")
st.write("Upload a Chest X-ray or medical image (JPEG, PNG, DICOM) to run AI inference.")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
mapping_file = os.path.join(BASE_DIR, "results", "class_mapping.json")
if os.path.exists(mapping_file):
    with open(mapping_file, "r") as f:
        class_map = json.load(f)
        CLASSES = [k for k, v in sorted(class_map.items(), key=lambda item: item[1])]

model_choice = st.selectbox("Select Model Architecture", ["ResNet50", "EfficientNet-B0"])
model_file = os.path.join(BASE_DIR, "models", "resnet50_best.pt") if model_choice == "ResNet50" else os.path.join(BASE_DIR, "models", "efficientnet_b0_best.pt")
if not os.path.exists(model_file):
    model_file = os.path.join(BASE_DIR, "models", "best_resnet50.pt") if model_choice == "ResNet50" else os.path.join(BASE_DIR, "models", "best_efficientnet.pt")

uploaded_file = st.file_uploader("Choose a medical image file...", type=["jpg", "jpeg", "png", "dcm"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🖼️ Uploaded Image")
        try:
            img_format = uploaded_file.name.split('.')[-1].upper()
            if uploaded_file.name.lower().endswith(".dcm"):
                image = read_dicom_file(uploaded_file.read())
            else:
                image = Image.open(uploaded_file).convert("RGB")
            
            st.image(image, use_container_width=True)
            st.write(f"**Filename:** `{uploaded_file.name}`")
            st.write(f"**Format:** `{img_format}`")
            st.write(f"**Dimensions:** `{image.width} x {image.height} px`")
        except Exception as e:
            st.error(f"Unsupported or corrupted image format. Error: {str(e)}")
            st.stop()
            
    if st.button("🚀 Analyze Image", type="primary"):
        with st.spinner("Processing image and generating Grad-CAM heatmap..."):
            try:
                predictor = MediScanPredictor(model_file, architecture=model_choice.lower().replace("-", "_"))
                res = predictor.predict(image)
                
                with col2:
                    st.subheader("📊 Analysis Results")
                    st.markdown(f"### Predicted Condition: **{res['predicted_class']}**")
                    
                    confidence_pct = res['confidence'] * 100
                    if confidence_pct < 60.0:
                        st.warning(f"⚠️ Low Confidence Prediction ({confidence_pct:.2f}%)")
                    elif confidence_pct > 85.0:
                        st.markdown(f"<span class='badge-success'>Confidence: {confidence_pct:.2f}%</span>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<span class='badge-warning'>Confidence: {confidence_pct:.2f}%</span>", unsafe_allow_html=True)
                        
                    st.caption(f"Inference Time: {res['inference_time']:.4f} seconds")
                    
                    st.markdown("#### Class Probabilities")
                    for cls_name, prob in res['predictions'].items():
                        st.progress(prob, text=f"{cls_name}: {prob*100:.2f}%")
                        
                # Save upload image and Grad-CAM output for persistent prediction history
                uploads_dir = os.path.join(BASE_DIR, "outputs/uploads")
                user_gradcam_dir = os.path.join(BASE_DIR, "outputs/gradcam/user_uploads")
                os.makedirs(uploads_dir, exist_ok=True)
                os.makedirs(user_gradcam_dir, exist_ok=True)
                
                t_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_orig_fname = f"{t_stamp}_{uploaded_file.name}"
                save_orig_path = os.path.join(uploads_dir, save_orig_fname)
                res["original_image"].save(save_orig_path)
                
                save_overlay_path = None
                save_heatmap_path = None
                if res["heatmap"] is not None:
                    save_heatmap_fname = f"{t_stamp}_heatmap_{uploaded_file.name}.png"
                    save_heatmap_path = os.path.join(user_gradcam_dir, save_heatmap_fname)
                    res["heatmap"].save(save_heatmap_path)

                if res["overlay"] is not None:
                    save_overlay_fname = f"{t_stamp}_overlay_{uploaded_file.name}.png"
                    save_overlay_path = os.path.join(user_gradcam_dir, save_overlay_fname)
                    res["overlay"].save(save_overlay_path)
                    
                # Auto-Detect Dataset Ground Truth via SHA-256 Hash Matching
                matched_data = match_image_hash(save_orig_path)
                actual_cls = "Unknown"
                source_str = "External Upload"
                dataset_split = "N/A"
                is_correct = None
                
                if matched_data:
                    actual_cls = matched_data["class"].upper()
                    dataset_split = matched_data["split"].capitalize()
                    source_str = f"Uploaded Chest X-Ray Dataset ({dataset_split})"
                    pred_cls = res["predicted_class"].upper()
                    is_correct = (pred_cls == actual_cls)
                    
                record = {
                    "filename": uploaded_file.name,
                    "image_path": save_orig_path,
                    "heatmap_path": save_heatmap_path,
                    "gradcam_path": save_overlay_path,
                    "predicted_class": res["predicted_class"].upper(),
                    "confidence": round(res["confidence"] * 100, 2),
                    "actual_class": actual_cls,
                    "dataset_split": dataset_split,
                    "source": source_str,
                    "correct": is_correct,
                    "model": model_choice,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                save_prediction(record)
                
                st.markdown("---")
                st.subheader("🔍 Grad-CAM Visual Explainability")
                
                if res['heatmap'] is not None and res['overlay'] is not None:
                    gc1, gc2, gc3 = st.columns(3)
                    with gc1:
                        st.caption("Original Image")
                        st.image(res['original_image'], use_container_width=True)
                    with gc2:
                        st.caption("Grad-CAM Heatmap")
                        st.image(res['heatmap'], use_container_width=True)
                    with gc3:
                        st.caption("Overlay Visual")
                        st.image(res['overlay'], use_container_width=True)
                else:
                    st.warning("Prediction succeeded, but Grad-CAM heatmap visualization could not be generated for this model layer.")
                    
            except Exception as e:
                st.error(f"Error running inference: {str(e)}")

st.markdown("""
    <div class="disclaimer-box">
        <strong>Disclaimer:</strong> This prediction is generated by an AI model for educational and research purposes and should not be considered a clinical diagnosis.
    </div>
""", unsafe_allow_html=True)
