import streamlit as st

def render_sidebar():
    with st.sidebar:
        st.markdown("# 🩺 MediScan AI")
        st.caption("Medical Image Classification & Grad-CAM")
        st.divider()
        
        import torch
        device_str = "GPU (CUDA)" if torch.cuda.is_available() else "CPU Ready"
        
        st.markdown("### ⚙️ System Status")
        st.markdown("<div class='badge-success'><span class='status-dot'>●</span> Active Model: ResNet50</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='badge-success'><span class='status-dot'>●</span> Device: {device_str}</div>", unsafe_allow_html=True)
        st.divider()
        
        st.markdown("### 📌 Navigation")
        st.markdown("- Page selection available in sidebar menu above")
        
        st.divider()
        st.caption("MediScan v1.0.0 | Internship ML Project")
