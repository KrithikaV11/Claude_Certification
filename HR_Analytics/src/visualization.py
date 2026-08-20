"""Plotly chart builders for the dashboard.

Color usage follows the dataviz skill's reference palette (references/palette.md):
categorical slot 1 (blue, #2a78d6) for a single series / "stayed", slot 8 (red,
#e34948) for "left" as its paired opposite, and the blue<->red diverging pair with a
neutral gray midpoint for the correlation heatmap (polarity). Chrome (gridlines,
axis, ink) matches the light chart-surface tokens.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.analytics import find_attrition_column

BLUE = "#2a78d6"
RED = "#e34948"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
MUTED = "#898781"
INK = "#0b0b0b"
SURFACE = "#fcfcfb"
DIVERGING_SCALE = [[0.0, RED], [0.5, "#f0efec"], [1.0, BLUE]]

_LAYOUT_DEFAULTS = dict(
    plot_bgcolor=SURFACE,
    paper_bgcolor=SURFACE,
    font=dict(color=INK, family="system-ui, -apple-system, Segoe UI, sans-serif"),
    margin=dict(l=10, r=10, t=40, b=10),
)


def _apply_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(title=title, **_LAYOUT_DEFAULTS)
    return fig


def attrition_rate_bar(rates_df: pd.DataFrame, dimension: str) -> go.Figure:
    """Horizontal bar of attrition rate (%) by a categorical dimension. Single series -> one hue."""
    if rates_df.empty:
        return _apply_layout(go.Figure(), f"Attrition rate by {dimension} (no data)")

    ordered = rates_df.sort_values("attrition_rate", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["attrition_rate"],
            y=ordered[dimension].astype(str),
            orientation="h",
            marker_color=BLUE,
            text=[f"{v:.1f}%" for v in ordered["attrition_rate"]],
            textposition="outside",
            textfont=dict(color=INK),
            hovertemplate=f"%{{y}}<br>Attrition rate: %{{x:.1f}}%<br>Headcount: %{{customdata}}<extra></extra>",
            customdata=ordered["headcount"],
        )
    )
    fig.update_xaxes(title="Attrition rate (%)", gridcolor=GRID, zerolinecolor=AXIS, color=MUTED)
    fig.update_yaxes(title=None, color=MUTED)
    return _apply_layout(fig, f"Attrition rate by {dimension}")


def distribution_by_attrition(df: pd.DataFrame, column: str) -> go.Figure:
    """Overlaid histogram of a numeric column, split Stayed (blue) vs Left (red)."""
    attrition_col = find_attrition_column(df)
    if attrition_col is None or column not in df.columns:
        return _apply_layout(go.Figure(), f"{column} distribution (no attrition data)")

    fig = px.histogram(
        df,
        x=column,
        color=attrition_col,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={"Yes": RED, "No": BLUE, "yes": RED, "no": BLUE},
        nbins=25,
    )
    fig.update_traces(marker_line_width=0)
    fig.update_xaxes(title=column, gridcolor=GRID, zerolinecolor=AXIS, color=MUTED)
    fig.update_yaxes(title="Employees", gridcolor=GRID, color=MUTED)
    fig.update_layout(legend_title_text="Attrition", bargap=0.05)
    return _apply_layout(fig, f"{column} distribution by attrition")


def correlation_heatmap(df: pd.DataFrame, columns: list[str]) -> go.Figure:
    """Diverging blue<->red correlation heatmap (polarity: -1..1) with a neutral midpoint."""
    numeric_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 2:
        return _apply_layout(go.Figure(), "Correlation heatmap (not enough numeric columns)")

    corr = df[numeric_cols].corr().round(2)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            zmin=-1,
            zmax=1,
            colorscale=DIVERGING_SCALE,
            colorbar=dict(title="corr"),
            hovertemplate="%{y} vs %{x}: %{z}<extra></extra>",
        )
    )
    fig.update_xaxes(color=MUTED)
    fig.update_yaxes(color=MUTED)
    return _apply_layout(fig, "Correlation heatmap")
