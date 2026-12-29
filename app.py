"""TelecomGuard AI - Streamlit entry point.

Run with:  streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

st.set_page_config(page_title="TelecomGuard AI", page_icon=":material/cell_tower:", layout="wide",
                   initial_sidebar_state="expanded")

from src.ui import _model_problem, get_bundle, inject_css, model_controls  # noqa: E402

inject_css()

# The folder is not called "pages": Streamlit would treat that name as its older automatic navigation and could show
# a sub-page without this sidebar when its URL is opened directly.
pages = [
    st.Page("app_pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("app_pages/2_Customer_Prediction.py", title="Customer Prediction", icon=":material/person_search:"),
    st.Page("app_pages/3_Model_Performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page("app_pages/4_Explainable_AI.py", title="Explainable AI", icon=":material/psychology:"),
    st.Page("app_pages/5_Retention_Intelligence.py", title="Retention Intelligence", icon=":material/support_agent:"),
    st.Page("app_pages/6_What_If_Simulator.py", title="What-if Simulator", icon=":material/tune:"),
    st.Page("app_pages/7_Dataset_Explorer.py", title="Dataset Explorer", icon=":material/table_view:"),
    st.Page("app_pages/8_Prediction_Reliability.py", title="Prediction Reliability", icon=":material/verified:"),
    st.Page("app_pages/9_Model_Lab.py", title="Model Lab", icon=":material/science:"),
]
navigation = st.navigation(pages)

with st.sidebar:
    st.markdown("### TelecomGuard AI")
    st.caption("Explainable churn prediction and retention intelligence")
    if not _model_problem():
        st.divider()
        model_controls()
        b = get_bundle()
        st.caption(f"**Risk bands:** Low < {b.t_low:.0%} <= Medium < {b.t_high:.0%} <= High. "
                   "They are fixed and do not move with the churn-flag threshold.")

navigation.run()
