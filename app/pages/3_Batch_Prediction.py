import streamlit as st
import pandas as pd
import os
import sys
from datetime import datetime
from PIL import Image

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.components.styles import apply_custom_styles
from app.components.sidebar import render_sidebar
from src.predict import MediScanPredictor
from src.preprocessing import read_dicom_file

st.set_page_config(page_title="MediScan - Batch Prediction", page_icon="📁", layout="wide")
apply_custom_styles()
render_sidebar()

st.title("📁 Batch Medical Image Prediction")
st.write("Upload multiple medical images to process in batch and export prediction results as CSV.")

uploaded_files = st.file_uploader("Upload multiple images...", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if uploaded_files:
    st.write(f"Total Images Uploaded: **{len(uploaded_files)}**")
    
    if st.button("⚡ Run Batch Analysis"):
        results = []
        BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
        model_path = os.path.join(BASE_DIR, "models", "best_resnet50.pt")
        predictor = MediScanPredictor(model_path, architecture="resnet50")
        
        progress_bar = st.progress(0)
        
        for i, file in enumerate(uploaded_files):
            try:
                if file.name.lower().endswith(".dcm"):
                    img = read_dicom_file(file.read())
                    img_fmt = "DICOM"
                else:
                    img = Image.open(file).convert("RGB")
                    img_fmt = file.name.split('.')[-1].upper()
                    
                res = predictor.predict(img)
                results.append({
                    "filename": file.name,
                    "image_format": img_fmt,
                    "predicted_class": res["predicted_class"],
                    "confidence_score": f"{res['confidence']*100:.2f}%",
                    "inference_time": f"{res['inference_time']:.4f} sec",
                    "model_name": "ResNet50",
                    "prediction_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "status": "Success"
                })
            except Exception as e:
                results.append({
                    "filename": file.name,
                    "image_format": "Unknown",
                    "predicted_class": "Error",
                    "confidence_score": "0.00%",
                    "inference_time": "0.0000 sec",
                    "model_name": "ResNet50",
                    "prediction_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "status": f"Failed ({str(e)})"
                })
            progress_bar.progress((i + 1) / len(uploaded_files))
            
        df_results = pd.DataFrame(results)
        st.subheader("📋 Batch Inference Results")
        st.dataframe(df_results, use_container_width=True)
        
        csv_data = df_results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Results CSV",
            data=csv_data,
            file_name="mediscan_batch_predictions.csv",
            mime="text/csv",
            type="primary"
        )
