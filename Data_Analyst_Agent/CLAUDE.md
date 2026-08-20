# AI Data Analyst Agent — Project Guidelines & Specifications

## 1. Project Overview
This project is an end-to-end autonomous **Data Analysis AI Agent** built using **LangGraph** for workflow orchestration and **Streamlit** for a single-page interactive web interface.

The agent automates the entire data lifecycle:
1. **Upload & Parse**: Accepts CSV/Excel files.
2. **Data Cleaning**: Detects and fixes missing values, incorrect data types, and duplicates.
3. **KPI Analysis**: Calculates summary statistics, trends, and key business metrics.
4. **Visualization**: Generates dynamic Plotly charts based on data structure.
5. **Anomaly Detection**: Identifies outliers and unexpected trends using statistical & ML methods.
6. **Insights & Recommendations**: Produces executive-level business summaries and actionable next steps.
7. **Interactive Q&A**: Allows users to chat with their data using an LLM-driven Pandas Code Interpreter node.

---

## 2. Tech Stack & Dependencies

* **Language**: Python 3.10+
* **Agent Framework**: `langgraph`, `langchain-openai` (or `langchain-anthropic`)
* **Data Processing**: `pandas`, `numpy`, `scikit-learn` (IsolationForest/Z-score)
* **Visualization**: `plotly`, `matplotlib`, `seaborn`
* **Frontend/UI**: `streamlit`
* **Environment Management**: `python-dotenv`

### `requirements.txt`
```text
langgraph>=0.1.0
langchain>=0.2.0
langchain-openai>=0.1.0
pandas>=2.0.0
openpyxl>=3.1.0
numpy>=1.24.0
scikit-learn>=1.3.0
plotly>=5.18.0
streamlit>=1.32.0
python-dotenv>=1.0.0