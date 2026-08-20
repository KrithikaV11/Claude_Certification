"""Streamlit UI for the AI Data Analyst Agent."""
import html

import pandas as pd
import streamlit as st

from agent.graph import build_graph
from agent.qna import answer_question
from agent.utils.io import load_dataframe

# Palette pulled from the project's validated dataviz reference (categorical +
# status slots) so the chrome matches the Plotly charts instead of clashing.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
VIOLET = "#4a3aa7"
GOOD = "#0ca30c"
WARNING = "#b8860b"
CRITICAL = "#d03b3b"

st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

h1, h2, h3, .kpi-value, .hero-banner h1, .feature-card h4, .sidebar-hero h2, .trend-card .delta {{
    font-family: 'Plus Jakarta Sans', 'system-ui', sans-serif !important;
}}

[data-testid="stSidebar"] input[type="radio"] {{ accent-color: {BLUE}; }}
[data-testid="stSidebar"] label {{ font-size: 0.95rem; padding: 2px 0; }}

.sidebar-hero {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, {BLUE} 0%, {VIOLET} 100%);
    color: #ffffff;
    border-radius: 14px;
    padding: 20px 16px;
    margin-bottom: 14px;
    box-shadow: 0 6px 16px rgba(74,58,167,0.35);
}}
.sidebar-hero::after {{
    content: "";
    position: absolute; top: -30px; right: -30px;
    width: 100px; height: 100px; border-radius: 50%;
    background: rgba(255,255,255,0.15);
}}
.sidebar-hero h2 {{ margin: 0; font-size: 1.35rem; }}
.sidebar-hero p {{ margin: 4px 0 0 0; opacity: 0.92; font-size: 0.85rem; }}

.section-title {{
    display: flex;
    align-items: center;
    gap: 10px;
    border-left: 6px solid var(--accent, {BLUE});
    padding: 4px 0 4px 14px;
    margin: 6px 0 20px 0;
}}
.section-title h2 {{
    margin: 0;
    background: linear-gradient(90deg, var(--accent, {BLUE}), #0b0b0b 140%);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}}

.kpi-card {{
    position: relative;
    background: linear-gradient(160deg, color-mix(in srgb, var(--accent, {BLUE}) 12%, white) 0%, #ffffff 65%);
    border: 1px solid color-mix(in srgb, var(--accent, {BLUE}) 25%, white);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 2px 6px rgba(11,11,11,0.06);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
.kpi-card:hover {{ transform: translateY(-3px); box-shadow: 0 10px 20px rgba(11,11,11,0.12); }}
.kpi-icon {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 36px; height: 36px; border-radius: 10px;
    background: var(--accent, {BLUE}); font-size: 1.1rem;
    margin-bottom: 10px;
}}
.kpi-label {{
    color: #52514e;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}}
.kpi-value {{ color: #0b0b0b; font-size: 2rem; font-weight: 800; }}

.badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 0 8px 8px 0;
}}
.badge-good {{ background: #e7f6e7; color: #0a6b0a; }}
.badge-warning {{ background: #fdf1dc; color: #8a5a00; }}
.badge-critical {{ background: #fbe4e4; color: #a12727; }}

.insight-card {{
    background: linear-gradient(160deg, #fff8e6 0%, #fffdf5 100%);
    border-left: 6px solid {YELLOW};
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: 0 2px 8px rgba(237,161,0,0.12);
}}

.context-strip {{
    display: flex;
    align-items: center;
    gap: 22px;
    background: linear-gradient(90deg, #ffffff 0%, #f5f8fd 100%);
    border: 1px solid #e1e0d9;
    border-radius: 12px;
    padding: 12px 20px;
    margin-bottom: 18px;
    flex-wrap: wrap;
}}
.context-strip .item {{ font-size: 0.88rem; color: #52514e; }}
.context-strip .item b {{ color: #0b0b0b; }}

.feature-card {{
    background: #ffffff;
    border-radius: 14px;
    padding: 20px 18px;
    height: 100%;
    box-shadow: 0 2px 6px rgba(11,11,11,0.06);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
.feature-card:hover {{ transform: translateY(-4px); box-shadow: 0 12px 22px rgba(11,11,11,0.14); }}
.feature-icon {{
    display: flex; align-items: center; justify-content: center;
    width: 46px; height: 46px; border-radius: 50%;
    background: linear-gradient(135deg, var(--accent, {BLUE}), color-mix(in srgb, var(--accent, {BLUE}) 60%, white));
    font-size: 1.4rem;
    margin-bottom: 12px;
}}
.feature-card h4 {{ margin: 0 0 6px 0; }}
.feature-card p {{ margin: 0; color: #52514e; font-size: 0.88rem; }}

.hero-banner {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, {BLUE} 0%, {VIOLET} 100%);
    color: #ffffff;
    border-radius: 20px;
    padding: 44px 38px;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(74,58,167,0.28);
}}
.hero-banner::before {{
    content: ""; position: absolute; top: -60px; right: -40px;
    width: 220px; height: 220px; border-radius: 50%;
    background: rgba(255,255,255,0.12);
}}
.hero-banner::after {{
    content: ""; position: absolute; bottom: -80px; right: 120px;
    width: 160px; height: 160px; border-radius: 50%;
    background: rgba(255,255,255,0.08);
}}
.hero-badge {{
    display: inline-block; background: rgba(255,255,255,0.18);
    padding: 5px 14px; border-radius: 999px; font-size: 0.8rem;
    font-weight: 700; letter-spacing: 0.03em; margin-bottom: 12px;
}}
.hero-banner h1 {{ margin: 0 0 10px 0; color: #ffffff; font-size: 2.3rem; }}
.hero-banner p {{ margin: 0; opacity: 0.94; font-size: 1.08rem; max-width: 640px; }}

.trend-card {{
    background: #ffffff;
    border: 1px solid #e1e0d9;
    border-radius: 12px;
    padding: 14px 16px;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}}
.trend-card:hover {{ transform: translateY(-2px); box-shadow: 0 8px 16px rgba(11,11,11,0.08); }}
.trend-card .name {{ font-size: 0.85rem; color: #52514e; margin-bottom: 4px; }}
.trend-card .delta {{ font-size: 1.4rem; font-weight: 800; }}
.trend-up {{ color: #0a6b0a; }}
.trend-down {{ color: #a12727; }}
.trend-flat {{ color: #52514e; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def section_title(icon: str, title: str, color: str) -> None:
    st.markdown(
        f'<div class="section-title" style="--accent:{color}"><h2>{icon} {html.escape(title)}</h2></div>',
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value, color: str, icon: str = "") -> str:
    icon_html = f'<div class="kpi-icon">{icon}</div>' if icon else ""
    return (
        f'<div class="kpi-card" style="--accent:{color}">'
        f"{icon_html}"
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f"</div>"
    )


def badge(label: str, level: str) -> str:
    icons = {"good": "✅", "warning": "⚠️", "critical": "🔴"}
    return f'<span class="badge badge-{level}">{icons[level]} {html.escape(label)}</span>'


def trend_card(name: str, info: dict) -> str:
    pct = info.get("pct_change")
    if pct is None:
        arrow, cls, pct_text = "→", "trend-flat", "n/a"
    elif pct > 0:
        arrow, cls, pct_text = "▲", "trend-up", f"+{pct}%"
    elif pct < 0:
        arrow, cls, pct_text = "▼", "trend-down", f"{pct}%"
    else:
        arrow, cls, pct_text = "→", "trend-flat", "0%"
    return (
        '<div class="trend-card">'
        f'<div class="name">{html.escape(name)}</div>'
        f'<div class="delta {cls}">{arrow} {pct_text}</div>'
        f'<div class="name">{info["first"]:.2f} → {info["last"]:.2f}</div>'
        "</div>"
    )


def feature_card(icon: str, title: str, desc: str, color: str) -> str:
    return (
        f'<div class="feature-card" style="--accent:{color}">'
        f'<div class="feature-icon">{icon}</div>'
        f"<h4>{html.escape(title)}</h4>"
        f"<p>{html.escape(desc)}</p>"
        "</div>"
    )


if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "page" not in st.session_state:
    st.session_state.page = "Overview & KPIs"
if "source_name" not in st.session_state:
    st.session_state.source_name = None

PAGES = {
    "Overview & KPIs": "📊",
    "Charts": "📈",
    "Anomalies": "🚨",
    "Insights": "💡",
    "Chat with Data": "💬",
}
PAGE_COLOR = {
    "Overview & KPIs": BLUE,
    "Charts": AQUA,
    "Anomalies": CRITICAL,
    "Insights": YELLOW,
    "Chat with Data": VIOLET,
}

with st.sidebar:
    st.markdown(
        '<div class="sidebar-hero"><h2>📊 AI Data Analyst</h2>'
        "<p>Upload → clean → analyze → chat</p></div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload data", type=["csv", "xlsx", "xls"])

    if uploaded_file is not None and st.button("Run Analysis", type="primary", use_container_width=True):
        with st.spinner("Loading and analyzing data..."):
            try:
                df = load_dataframe(uploaded_file)
                graph = build_graph(include_insights=True)
                result = graph.invoke({"df": df})
                st.session_state.analysis = result
                st.session_state.chat_history = []
                st.session_state.source_name = uploaded_file.name
            except Exception as exc:  # noqa: BLE001 - surface to the user
                st.error(f"Analysis failed: {exc}")

    st.divider()

    if st.session_state.analysis is not None:
        st.caption(f"Loaded: **{html.escape(st.session_state.source_name)}**")
        labels = [f"{PAGES[name]}  {name}" for name in PAGES]
        current_index = list(PAGES).index(st.session_state.page)
        chosen = st.radio("Navigate", labels, index=current_index, label_visibility="collapsed")
        st.session_state.page = list(PAGES)[labels.index(chosen)]

        st.divider()
        if st.button("Reset", use_container_width=True):
            st.session_state.analysis = None
            st.session_state.chat_history = []
            st.session_state.source_name = None
            st.rerun()
    else:
        st.info("Upload a file and click **Run Analysis** to unlock navigation.")

result = st.session_state.analysis

if result is None:
    st.markdown(
        '<div class="hero-banner">'
        '<span class="hero-badge">✨ AI-POWERED</span>'
        "<h1>📊 AI Data Analyst Agent</h1>"
        "<p>Upload a CSV or Excel file in the sidebar and click <b>Run Analysis</b> to get "
        "automated cleaning, KPIs, charts, anomaly detection, and insights.</p></div>",
        unsafe_allow_html=True,
    )
    features = [
        ("🧹", "Clean", "Fixes missing values, dtypes, and duplicates automatically.", BLUE),
        ("📈", "Analyze", "Summary stats, top categories, and trend detection.", AQUA),
        ("🚨", "Detect", "Z-score and Isolation Forest anomaly detection.", ORANGE),
        ("💬", "Chat", "Ask questions in plain English, answered with live pandas code.", VIOLET),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc, color) in zip(cols, features):
        with col:
            st.markdown(feature_card(icon, title, desc, color), unsafe_allow_html=True)
else:
    df = result["df"]
    page = st.session_state.page

    kpis = result["kpis"]
    st.markdown(
        '<div class="context-strip">'
        f'<span class="item">📁 <b>{html.escape(st.session_state.source_name)}</b></span>'
        f'<span class="item">Rows: <b>{kpis["row_count"]}</b></span>'
        f'<span class="item">Columns: <b>{kpis["column_count"]}</b></span>'
        f'<span class="item">Missing-value columns: <b>{len(kpis["missing_by_column"])}</b></span>'
        "</div>",
        unsafe_allow_html=True,
    )

    if page == "Overview & KPIs":
        section_title("📊", "Overview & KPIs", PAGE_COLOR[page])

        st.subheader("Cleaning report")
        report = result["cleaning_report"]
        dup_level = "warning" if report["duplicates_removed"] else "good"
        badges_html = badge(f"{report['duplicates_removed']} duplicates removed", dup_level)
        for col, kind in report["dtype_coercions"].items():
            badges_html += badge(f"{col} → {kind}", "warning")
        for col, info in report["imputations"].items():
            badges_html += badge(f"{col}: {info['count']} imputed ({info['strategy']})", "warning")
        st.markdown(badges_html, unsafe_allow_html=True)

        st.subheader("Key metrics")
        kpis = result["kpis"]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(kpi_card("Rows", kpis["row_count"], BLUE, "🔢"), unsafe_allow_html=True)
        with col2:
            st.markdown(kpi_card("Columns", kpis["column_count"], AQUA, "🗂️"), unsafe_allow_html=True)
        with col3:
            st.markdown(kpi_card("Columns with missing values", len(kpis["missing_by_column"]), ORANGE, "❓"), unsafe_allow_html=True)

        if kpis["trends"]:
            st.write("")
            st.subheader("Trends")
            n = min(len(kpis["trends"]), 4)
            trend_cols = st.columns(n)
            for i, (name, info) in enumerate(kpis["trends"].items()):
                with trend_cols[i % n]:
                    st.markdown(trend_card(name, info), unsafe_allow_html=True)

        st.write("")
        if kpis["top_categories"]:
            st.subheader("Top categories")
            n = min(len(kpis["top_categories"]), 3)
            cat_cols = st.columns(n)
            for i, (col, counts) in enumerate(kpis["top_categories"].items()):
                with cat_cols[i % n]:
                    st.write(f"**{col}**")
                    st.dataframe(pd.Series(counts, name="count"))

        if kpis["numeric_summary"]:
            with st.expander("Numeric summary"):
                st.dataframe(pd.DataFrame(kpis["numeric_summary"]))

        with st.expander("Cleaned data preview (first 50 rows)"):
            st.dataframe(df.head(50))

    elif page == "Charts":
        section_title("📈", "Charts", PAGE_COLOR[page])
        figures = result["figures"]
        full_width = [f for f in figures if f["title"] == "Correlation heatmap"]
        grid = [f for f in figures if f["title"] != "Correlation heatmap"]

        chart_cols = st.columns(2)
        for i, fig_entry in enumerate(grid):
            with chart_cols[i % 2]:
                with st.container(border=True):
                    st.plotly_chart(fig_entry["figure"], use_container_width=True)

        for fig_entry in full_width:
            with st.container(border=True):
                st.plotly_chart(fig_entry["figure"], use_container_width=True)

    elif page == "Anomalies":
        section_title("🚨", "Anomalies", PAGE_COLOR[page])
        anomalies = result["anomalies"]

        summary_html = ""
        for col, count in anomalies["summary"].items():
            level = "critical" if count > 10 else "warning"
            summary_html += badge(f"{col}: {count}", level)
        if summary_html:
            st.markdown(summary_html, unsafe_allow_html=True)
        else:
            st.markdown(badge("No anomalies detected", "good"), unsafe_allow_html=True)

        if anomalies["zscore_flags"]:
            st.write("Z-score flagged rows (per column)")
            for col, rows in anomalies["zscore_flags"].items():
                st.write(f"**{col}**: {len(rows)} rows")
                st.dataframe(df.loc[rows])
        if anomalies["isolation_forest_rows"]:
            st.write(f"Isolation Forest multivariate outliers: {len(anomalies['isolation_forest_rows'])} rows")
            st.dataframe(df.loc[anomalies["isolation_forest_rows"]])

    elif page == "Insights":
        section_title("💡", "Insights", PAGE_COLOR[page])
        st.markdown('<div class="insight-card">', unsafe_allow_html=True)
        st.markdown(result["insights"])
        st.markdown("</div>", unsafe_allow_html=True)

    elif page == "Chat with Data":
        section_title("💬", "Chat with your data", PAGE_COLOR[page])
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("table") is not None:
                    st.dataframe(msg["table"])
                if msg.get("fig") is not None:
                    st.plotly_chart(msg["fig"], use_container_width=True)

        question = st.chat_input("Ask a question about your data...")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.spinner("Thinking..."):
                outcome = answer_question(df, question)

            if outcome["error"]:
                reply = {
                    "role": "assistant",
                    "content": f"Error: {outcome['error']}\n\nCode attempted:\n```python\n{outcome['code']}\n```",
                }
            else:
                value = outcome["result"]
                table = value if isinstance(value, (pd.DataFrame, pd.Series)) else None
                content = "" if table is not None else str(value)
                reply = {
                    "role": "assistant",
                    "content": content or "Here's what I found:",
                    "table": table.to_frame() if isinstance(table, pd.Series) else table,
                    "fig": outcome["fig"],
                }
            st.session_state.chat_history.append(reply)
            st.rerun()
