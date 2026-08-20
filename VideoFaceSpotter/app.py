from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="ChronoTrace — CCTV Forensics", layout="wide")

st.markdown(
    """
    <style>
        .block-container { padding: 0 !important; max-width: 100% !important; }
        header[data-testid="stHeader"] { display: none; }
        iframe { min-height: 100vh; }
    </style>
    """,
    unsafe_allow_html=True,
)

html_path = Path(__file__).parent / "index.html"
html_content = html_path.read_text(encoding="utf-8")

components.html(html_content, height=1200, scrolling=True)
