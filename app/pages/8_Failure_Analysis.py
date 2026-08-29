import streamlit as st
import os
import sys
import json
import pandas as pd
from PIL import Image

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.components.styles import apply_custom_styles
from app.components.sidebar import render_sidebar
from src.prediction_store import load_prediction_history

st.set_page_config(page_title="MediScan - Error Analysis", page_icon="⚠️", layout="wide")
apply_custom_styles()
render_sidebar()

st.title("⚠️ Failure & Misclassification Analysis")
st.write("Automatic diagnostic analysis of test set evaluations and user-uploaded medical image predictions.")

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
results_dir = os.path.join(base_dir, "results")

# Load dataset test evaluation files if available
metrics_file = os.path.join(results_dir, "resnet50_metrics.json")
misclassified_file = os.path.join(results_dir, "misclassified_samples.json")
records_file = os.path.join(results_dir, "test_eval_records.json")

test_records = []
if os.path.exists(records_file):
    with open(records_file, "r") as f:
        test_records = json.load(f)

test_misclassifications = []
if os.path.exists(misclassified_file):
    with open(misclassified_file, "r") as f:
        test_misclassifications = json.load(f)

# Load user uploaded prediction history
user_history = load_prediction_history()

# ==================================================
# SECTION 1: SUMMARY GROUPS (TEST DATASET vs USER UPLOADS)
# ==================================================
st.markdown("### 📊 Summary Metrics")
tab_summary1, tab_summary2 = st.tabs(["A. Test Dataset Evaluation", "B. User Upload Analysis"])

with tab_summary1:
    if test_records:
        total_test = len(test_records)
        corr_test = len([r for r in test_records if r.get("correct")])
        err_test = len(test_misclassifications)
        err_rate = (err_test / total_test * 100) if total_test > 0 else 0.0
        avg_err_conf = (sum(m.get("confidence", 0) for m in test_misclassifications) / err_test) if err_test > 0 else 0.0
        
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: st.metric("Total Test Images", total_test)
        with c2: st.metric("Correct Predictions", corr_test)
        with c3: st.metric("Misclassified Images", err_test)
        with c4: st.metric("Error Rate", f"{err_rate:.1f}%")
        with c5: st.metric("Avg Error Confidence", f"{avg_err_conf:.1f}%")
    else:
        st.info("ℹ️ Test dataset evaluation has not been generated yet. Run `python src/train_and_evaluate.py` to populate test metrics.")

with tab_summary2:
    total_up = len(user_history)
    known_up = [u for u in user_history if u.get("actual_class") and u["actual_class"] != "Unknown"]
    unknown_up_count = total_up - len(known_up)
    known_errs = [u for u in known_up if u.get("correct") is False]
    avg_up_conf = (sum(u.get("confidence", 0) for u in user_history) / total_up) if total_up > 0 else 0.0
    
    u1, u2, u3, u4, u5 = st.columns(5)
    with u1: st.metric("Total Uploads", total_up)
    with u2: st.metric("Known Ground Truth", len(known_up))
    with u3: st.metric("External Uploads", unknown_up_count)
    with u4: st.metric("Auto-Detected Errors", len(known_errs))
    with u5: st.metric("Avg Upload Confidence", f"{avg_up_conf:.1f}%" if total_up > 0 else "N/A")

st.markdown("---")

# ==================================================
# SECTION 2: RECENT UPLOADED X-RAY ANALYSIS
# ==================================================
st.subheader("📤 Recent Uploaded X-Ray Predictions & Automatic Ground-Truth")
st.write("Automatic ground-truth matching via SHA-256 hash lookup against the dataset index.")

if user_history:
    df_history_display = []
    for u in user_history:
        act_cls = u.get("actual_class", "Unknown")
        if act_cls == "Unknown":
            status_text = "Ground truth unavailable"
        elif u.get("correct"):
            status_text = "✓ Correct Prediction"
        else:
            status_text = "⚠️ Misclassified"
            
        df_history_display.append({
            "Filename": u.get("filename"),
            "Predicted Class": u.get("predicted_class"),
            "Confidence": f"{u.get('confidence', 0):.2f}%",
            "Actual Class": act_cls,
            "Dataset Split": u.get("dataset_split", "N/A"),
            "Source": u.get("source", "External Upload"),
            "Status": status_text,
            "Timestamp": u.get("timestamp")
        })
        
    st.dataframe(pd.DataFrame(df_history_display), use_container_width=True)
    
    # Selected Upload Detail Viewer with Read-Only Ground Truth Box
    st.markdown("#### 🔬 Inspect Selected Upload Details")
    selected_up_idx = st.selectbox(
        "Select Uploaded Image",
        range(len(user_history)),
        format_func=lambda i: f"#{i+1}: {user_history[i]['filename']} (Pred: {user_history[i]['predicted_class']} | Actual: {user_history[i]['actual_class']})"
    )
    
    target_up = user_history[selected_up_idx]
    
    # Read-Only Ground Truth Info Box
    if target_up.get("actual_class") and target_up["actual_class"] != "Unknown":
        st.success(f"📌 **Ground Truth Auto-Detected:** Actual Class: `{target_up['actual_class']}` | Dataset Split: `{target_up.get('dataset_split', 'N/A')}` | Source: `{target_up.get('source')}`")
    else:
        st.info(f"📌 **Ground Truth Notice:** Actual Class: `Unknown` | Source: `{target_up.get('source')}` (External upload not found in dataset index)")

    up_g1, up_g2 = st.columns(2)
    with up_g1:
        st.caption("Uploaded Chest X-Ray")
        if target_up.get("image_path") and os.path.exists(target_up["image_path"]):
            st.image(Image.open(target_up["image_path"]), use_container_width=True)
        else:
            st.info("Image file path unavailable")
    with up_g2:
        st.caption("Grad-CAM Heatmap Overlay")
        if target_up.get("gradcam_path") and os.path.exists(target_up["gradcam_path"]):
            st.image(Image.open(target_up["gradcam_path"]), use_container_width=True)
        else:
            st.warning("Grad-CAM not available for this prediction.")
            
else:
    st.info("No user-uploaded images analyzed yet. Upload and analyze an image on the Classification page to view automatic tracking.")

# ==================================================
# SECTION 3: UPLOADED IMAGE MISCLASSIFICATIONS
# ==================================================
st.markdown("---")
st.subheader("🚨 Uploaded Image Misclassifications (Auto-Detected)")
uploaded_misclass = [u for u in user_history if u.get("actual_class") and u["actual_class"] != "Unknown" and u.get("correct") is False]

if uploaded_misclass:
    st.dataframe(pd.DataFrame(uploaded_misclass), use_container_width=True)
else:
    st.info("No misclassified user uploads with known ground truth.")

# ==================================================
# SECTION 4: DATASET TEST MISCLASSIFICATIONS
# ==================================================
st.markdown("---")
st.subheader("🔬 Test Dataset Misclassifications")

if test_misclassifications:
    st.write(f"Total Test Set Misclassifications: **{len(test_misclassifications)}**")
    st.dataframe(pd.DataFrame(test_misclassifications), use_container_width=True)
else:
    if test_records:
        st.success("✓ No misclassified samples were found in the current test evaluation dataset.")
    else:
        st.info("Test dataset evaluation file missing. Run `python src/train_and_evaluate.py` to evaluate.")

# ==================================================
# SECTION 5: COMMON FAILURE PATTERNS
# ==================================================
st.markdown("---")
st.subheader("❓ Possible Causes of Misclassification")
st.markdown("""
- **Low Contrast / Exposure Artifacts:** Sub-optimal X-ray brightness can mask subtle consolidation opacities.
- **Anatomical Overlap:** Rib shadows or external medical lines can mimic pulmonary infiltrates.
- **Borderline Manifestations:** Early mild pneumonia opacities below the 224x224 input resolution threshold.
- *Note: These are diagnostic guidelines for analysis and do not claim single-cause attribution.*
""")
