# HR Analytics AI

Streamlit dashboard + chatbot for exploring employee data, attrition patterns, and
AI-generated recommendations. See [CLAUDE.md](CLAUDE.md) for the full spec this app
implements.

## Setup

```bash
pip install -r requirements.txt
```

The AI layer runs on a **local Ollama model** - no API key, no data leaves the machine.

```bash
curl -fsSL https://ollama.com/install.sh | sh   # if not already installed
ollama pull llama3.2:3b
```

The dashboard and KPIs work regardless. The **Recommendations** and **Ask AI** tabs
need the Ollama service running and reachable at `http://localhost:11434` (override
via `OLLAMA_HOST`/`HR_ANALYTICS_MODEL` in `.env`, see `.env.example`).

## Run tests

```bash
pytest tests/ -v
```

## Run the app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload a CSV/Excel file in the sidebar, or leave it
empty to explore the bundled synthetic sample dataset (`data/sample_hr_data.csv`).

## Architecture

```
User -> Frontend (Streamlit) -> Data Validation -> Analytics Engine (pandas)
      -> AI/LLM Layer (LangGraph + local Ollama model) -> Dashboard + Chatbot
```

- `src/data_validation.py` - validates uploaded files (type, size, emptiness)
- `src/analytics.py` - KPIs and attrition-driver detection (aggregate stats only)
- `src/visualization.py` - Plotly charts
- `src/governance.py` - PII redaction, sensitive-request refusal, audit logging
- `src/ai_workflow.py` - LangGraph workflow grounding the local Ollama model in computed stats
- `app.py` - Streamlit frontend

Audit trail is written to `logs/audit.log` (gitignored, contains no raw PII).
