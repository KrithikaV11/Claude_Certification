"""Builds the main analysis pipeline: clean -> KPIs -> anomalies -> visualize -> insights."""
from langgraph.graph import END, START, StateGraph

from agent.nodes.anomaly import detect_anomalies
from agent.nodes.cleaning import clean_data
from agent.nodes.insights import generate_insights
from agent.nodes.kpi import compute_kpis
from agent.nodes.visualization import generate_visualizations
from agent.state import AgentState


def build_graph(include_insights: bool = True):
    graph = StateGraph(AgentState)
    graph.add_node("clean", clean_data)
    graph.add_node("kpis", compute_kpis)
    graph.add_node("anomalies", detect_anomalies)
    graph.add_node("visualize", generate_visualizations)

    graph.add_edge(START, "clean")
    graph.add_edge("clean", "kpis")
    graph.add_edge("kpis", "anomalies")
    graph.add_edge("anomalies", "visualize")

    if include_insights:
        graph.add_node("insights", generate_insights)
        graph.add_edge("visualize", "insights")
        graph.add_edge("insights", END)
    else:
        graph.add_edge("visualize", END)

    return graph.compile()
