import streamlit as st
import pandas as pd
import os
import sys

# Add project root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.components.styles import apply_custom_styles
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="MediScan - Experiment History", page_icon="🧪", layout="wide")
apply_custom_styles()
render_sidebar()

st.title("🧪 MLflow Experiment Tracking History")
st.write("Logged hyperparameter experiments and evaluation metrics across model runs.")

csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../experiments/experiment_history.csv"))
if os.path.exists(csv_path):
    df_exp = pd.read_csv(csv_path)
    st.dataframe(df_exp, use_container_width=True)
    
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    best_row = df_exp.sort_values(by="test_accuracy", ascending=False).iloc[0]
    with c1:
        st.success(f"**Best Run:** `{best_row['run_id']}` ({best_row['model_architecture']})")
    with c2:
        st.success(f"**Best Accuracy:** {best_row['test_accuracy']*100:.1f}%")
    with c3:
        st.success(f"**Best F1 Score:** {best_row['f1_score']:.4f}")
else:
    st.info("No saved experiment runs found. Run `python src/train_and_evaluate.py` to log training runs.")
