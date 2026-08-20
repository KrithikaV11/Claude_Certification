"""HR Analytics AI - Streamlit frontend.

User -> Frontend -> Data Validation -> Analytics Engine -> AI/LLM Layer -> Dashboard + Chatbot
"""
import pandas as pd
import streamlit as st

from src.ai_workflow import answer_question, generate_recommendations, is_ai_available
from src.analytics import attrition_by_dimension, compute_kpis, find_attrition_column, identify_attrition_drivers
from src.config import APP_TITLE, ROLES, SAMPLE_DATA_PATH
from src.data_validation import validate_upload
from src.governance import audit_log, redact_pii
from src.visualization import attrition_rate_bar, correlation_heatmap, distribution_by_attrition

st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")


@st.cache_data(show_spinner=False)
def _load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DATA_PATH)


def _sidebar_load_data() -> tuple[pd.DataFrame | None, bool]:
    st.sidebar.header("Data")
    uploaded = st.sidebar.file_uploader("Upload employee data (CSV or Excel)", type=["csv", "xlsx"])

    if uploaded is None:
        st.sidebar.caption("No file uploaded - using the bundled sample dataset.")
        return _load_sample(), True

    result = validate_upload(uploaded)
    if not result.is_valid:
        st.sidebar.error(result.error_message)
        audit_log("upload_rejected", {"reason": result.error_message})
        return None, False

    if result.warning_message:
        st.sidebar.warning(result.warning_message)

    audit_log("upload_accepted", {"rows": len(result.dataframe), "columns": len(result.dataframe.columns)})
    return result.dataframe, False


def _sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    filtered = df

    if "Department" in df.columns:
        options = sorted(df["Department"].dropna().unique().tolist())
        selected = st.sidebar.multiselect("Department", options, default=options)
        filtered = filtered[filtered["Department"].isin(selected)]

    if "Gender" in df.columns:
        options = sorted(df["Gender"].dropna().unique().tolist())
        selected = st.sidebar.multiselect("Gender", options, default=options)
        filtered = filtered[filtered["Gender"].isin(selected)]

    if "Age" in df.columns and df["Age"].notna().any():
        lo, hi = int(df["Age"].min()), int(df["Age"].max())
        if lo < hi:
            selected_range = st.sidebar.slider("Age range", lo, hi, (lo, hi))
            filtered = filtered[filtered["Age"].between(*selected_range)]

    if "OverTime" in df.columns:
        options = sorted(df["OverTime"].dropna().unique().tolist())
        selected = st.sidebar.multiselect("OverTime", options, default=options)
        filtered = filtered[filtered["OverTime"].isin(selected)]

    return filtered


def _render_kpi_cards(kpis: dict) -> None:
    cols = st.columns(5)
    cols[0].metric("Headcount", kpis.get("headcount", "-"))
    attrition_rate = kpis.get("attrition_rate")
    cols[1].metric("Attrition rate", f"{attrition_rate}%" if attrition_rate is not None else "N/A")
    tenure = kpis.get("avg_tenure_years")
    cols[2].metric("Avg. tenure (yrs)", tenure if tenure is not None else "N/A")
    income = kpis.get("avg_monthly_income")
    cols[3].metric("Avg. monthly income", f"${income:,.0f}" if income is not None else "N/A")
    satisfaction = kpis.get("avg_job_satisfaction")
    cols[4].metric("Avg. job satisfaction (1-4)", satisfaction if satisfaction is not None else "N/A")


def _render_dashboard_tab(df: pd.DataFrame) -> None:
    kpis = compute_kpis(df)
    _render_kpi_cards(kpis)
    st.divider()

    attrition_col = find_attrition_column(df)
    if attrition_col is None:
        st.info("No attrition/churn column detected in this dataset - showing general workforce charts only.")

    categorical_dims = [c for c in ["Department", "JobRole", "OverTime", "Gender", "MaritalStatus"] if c in df.columns]
    numeric_dims = [c for c in ["Age", "YearsAtCompany", "MonthlyIncome", "DistanceFromHome"] if c in df.columns]

    col1, col2 = st.columns(2)
    with col1:
        if categorical_dims and attrition_col:
            dimension = st.selectbox("Break down attrition rate by:", categorical_dims, key="dim_select")
            rates = attrition_by_dimension(df, dimension)
            st.plotly_chart(attrition_rate_bar(rates, dimension), use_container_width=True)
    with col2:
        if numeric_dims and attrition_col:
            numeric_dim = st.selectbox("Distribution by attrition:", numeric_dims, key="numeric_select")
            st.plotly_chart(distribution_by_attrition(df, numeric_dim), use_container_width=True)

    if numeric_dims and len(numeric_dims) >= 2:
        st.plotly_chart(correlation_heatmap(df, numeric_dims), use_container_width=True)


def _render_recommendations_tab(df: pd.DataFrame) -> None:
    kpis = compute_kpis(df)
    drivers = identify_attrition_drivers(df)

    if not drivers:
        st.info("No attrition column detected, or not enough data to identify drivers.")
        return

    st.subheader("Top attrition drivers (computed from your data)")
    st.dataframe(pd.DataFrame(drivers), use_container_width=True, hide_index=True)

    if not is_ai_available():
        st.warning("The local AI model (Ollama) isn't reachable. Run `ollama serve` and ensure the model is pulled.")
        return

    if st.button("Generate AI recommendations", type="primary"):
        with st.spinner("Analyzing patterns..."):
            recommendations = generate_recommendations(kpis, drivers)
        st.markdown(recommendations)


def _render_chat_tab(df: pd.DataFrame) -> None:
    if not is_ai_available():
        st.warning("The local AI model (Ollama) isn't reachable. Run `ollama serve` and ensure the model is pulled.")
        return

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for role, content in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(content)

    question = st.chat_input("Ask about attrition, KPIs, or workforce trends...")
    if question:
        st.session_state.chat_history.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)

        kpis = compute_kpis(df)
        drivers = identify_attrition_drivers(df)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = answer_question(question, kpis, drivers)
            st.markdown(answer)
        st.session_state.chat_history.append(("assistant", answer))


def main() -> None:
    st.title(APP_TITLE)
    st.caption("Analyze employee data, identify attrition patterns, and ask questions about your workforce.")

    role = st.sidebar.selectbox("Role", ROLES, help="Gates the level of detail shown (demo RBAC).")

    df, is_sample = _sidebar_load_data()
    if df is None:
        st.stop()

    if is_sample:
        st.info("Showing the bundled sample dataset. Upload your own CSV/Excel file in the sidebar to analyze it.")

    if role != "HR Admin":
        df = redact_pii(df)

    filtered_df = _sidebar_filters(df)
    if filtered_df.empty:
        st.warning("No rows match the current filters.")
        st.stop()

    tab_dashboard, tab_recommendations, tab_chat = st.tabs(["Dashboard", "Recommendations", "Ask AI"])
    with tab_dashboard:
        _render_dashboard_tab(filtered_df)
    with tab_recommendations:
        _render_recommendations_tab(filtered_df)
    with tab_chat:
        _render_chat_tab(filtered_df)


if __name__ == "__main__":
    main()
