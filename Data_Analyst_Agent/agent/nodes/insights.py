"""LLM-generated executive summary and recommendations from KPI/anomaly summaries."""
import json

from agent.llm import get_llm

SYSTEM_PROMPT = """You are a senior data analyst. You are given summary statistics, \
detected trends, and anomaly counts computed from a dataset (not the raw data itself). \
Write a concise executive summary (3-5 sentences) followed by a bulleted list of \
actionable recommendations. Be specific and reference the numbers given. Do not \
invent data that wasn't provided."""


def generate_insights(state: dict) -> dict:
    payload = {
        "kpis": state.get("kpis", {}),
        "cleaning_report": state.get("cleaning_report", {}),
        "anomaly_summary": state.get("anomalies", {}).get("summary", {}),
    }

    llm = get_llm()
    response = llm.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, default=str)},
        ]
    )
    return {"insights": response.content}
