import streamlit as st

def apply_custom_styles():
    st.markdown("""
        <style>
        /* Base Styling */
        .main {
            background-color: #f8fafc;
        }
        h1, h2, h3, h4 {
            color: #0f172a;
            font-family: 'Inter', -apple-system, sans-serif;
            font-weight: 600;
        }
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #0f172a;
        }
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            color: #f8fafc;
        }
        
        /* Card Containers */
        .med-card {
            background-color: #ffffff;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
            margin-bottom: 16px;
        }
        .med-metric-title {
            color: #64748b;
            font-size: 0.875rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }
        .med-metric-value {
            color: #0f172a;
            font-size: 1.75rem;
            font-weight: 700;
        }
        
        /* Badges */
        div.badge-success {
            background-color: #DCFCE7 !important;
            color: #166534 !important;
            padding: 6px 16px !important;
            border-radius: 9999px !important;
            font-size: 0.875rem !important;
            font-weight: 600 !important;
            display: inline-block !important;
            margin-bottom: 8px !important;
        }
        span.status-dot {
            color: #22C55E !important;
            font-size: 1rem !important;
            margin-right: 6px !important;
        }
        .badge-warning {
            background-color: #fef3c7;
            color: #78350f !important;
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
            margin-bottom: 6px;
        }
        .badge-danger {
            background-color: #fee2e2;
            color: #7f1d1d !important;
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
            margin-bottom: 6px;
        }

        /* Disclaimer Box */
        .disclaimer-box {
            background-color: #eff6ff;
            border-left: 4px solid #2563eb;
            padding: 16px;
            border-radius: 4px;
            margin: 20px 0;
            color: #1e3a8a;
            font-size: 0.9rem;
        }
        </style>
    """, unsafe_allow_html=True)
