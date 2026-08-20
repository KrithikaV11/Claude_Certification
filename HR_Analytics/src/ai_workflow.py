"""LangGraph workflow for the chatbot and recommendation generation.

Graph: classify -> guard (refuse sensitive/out-of-scope) -> ground (pull precomputed
stats) -> generate (local Ollama call, grounded-only) -> respond (log + return). Every
LLM call is grounded in aggregate KPI/driver data already computed by src.analytics -
never raw rows - so answers can't hallucinate numbers that aren't in the dataset.

Uses a local Ollama server (no API key, no data leaves the machine) instead of a
hosted LLM API.
"""
from typing import Any, TypedDict

import requests
from langgraph.graph import END, StateGraph

from src.config import MODEL_NAME, OLLAMA_HOST
from src.governance import audit_log, is_sensitive_request

REFUSAL_MESSAGE = (
    "I can't answer questions about a specific named individual's personal data - "
    "that falls outside data-minimization guardrails for this tool. I can share "
    "aggregate workforce statistics instead (e.g. attrition rate by department)."
)

SYSTEM_PROMPT = (
    "You are an HR analytics assistant. Answer ONLY using the aggregate statistics "
    "provided in the context below. Never invent numbers, names, or facts not present "
    "in the context. If the context doesn't contain enough information to answer, say so "
    "plainly. Never discuss or speculate about any named individual employee. Keep answers "
    "concise and business-appropriate."
)


class ChatState(TypedDict, total=False):
    question: str
    kpis: dict[str, Any]
    drivers: list[dict[str, Any]]
    is_sensitive: bool
    answer: str


def is_ai_available() -> bool:
    """Health check for the local Ollama server."""
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        return response.ok
    except requests.RequestException:
        return False


def _call_ollama(user_content: str) -> str:
    response = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": MODEL_NAME,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def _classify_and_guard(state: ChatState) -> ChatState:
    state["is_sensitive"] = is_sensitive_request(state["question"])
    return state


def _route(state: ChatState) -> str:
    return "guard" if state["is_sensitive"] else "generate"


def _guard(state: ChatState) -> ChatState:
    state["answer"] = REFUSAL_MESSAGE
    audit_log("chat_refused_sensitive_request", {"question_length": len(state["question"])})
    return state


def _generate(state: ChatState) -> ChatState:
    context = {"kpis": state.get("kpis", {}), "top_attrition_drivers": state.get("drivers", [])}
    try:
        content = (
            f"Context (aggregate workforce statistics only):\n{context}\n\n"
            f"Question: {state['question']}"
        )
        state["answer"] = _call_ollama(content)
        audit_log("chat_answered", {"question_length": len(state["question"])})
    except Exception as exc:
        state["answer"] = f"The local AI model is unavailable right now ({exc})."
        audit_log("chat_error", {"error": str(exc)})
    return state


def _build_graph():
    graph = StateGraph(ChatState)
    graph.add_node("classify", _classify_and_guard)
    graph.add_node("guard", _guard)
    graph.add_node("generate", _generate)
    graph.set_entry_point("classify")
    graph.add_conditional_edges("classify", _route, {"guard": "guard", "generate": "generate"})
    graph.add_edge("guard", END)
    graph.add_edge("generate", END)
    return graph.compile()


_GRAPH = _build_graph()


def answer_question(question: str, kpis: dict[str, Any], drivers: list[dict[str, Any]]) -> str:
    result = _GRAPH.invoke({"question": question, "kpis": kpis, "drivers": drivers})
    return result["answer"]


def generate_recommendations(kpis: dict[str, Any], drivers: list[dict[str, Any]]) -> str:
    if not is_ai_available():
        return "The local AI model (Ollama) isn't reachable right now - recommendations are unavailable."

    prompt = (
        "Based ONLY on the following aggregate workforce statistics, list the top 3-5 "
        "actionable recommendations to reduce attrition. Cite the specific numbers you're "
        "using for each recommendation. Do not invent data.\n\n"
        f"KPIs: {kpis}\nTop attrition drivers: {drivers}"
    )
    try:
        result = _call_ollama(prompt)
        audit_log("recommendations_generated", {})
        return result
    except Exception as exc:
        audit_log("recommendations_error", {"error": str(exc)})
        return f"The local AI model is unavailable right now ({exc})."
