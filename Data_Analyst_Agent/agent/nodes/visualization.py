"""Dynamic Plotly chart generation, styled from the validated dataviz reference palette."""
import plotly.graph_objects as go

SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

BLUE = "#2a78d6"       # sequential hue / categorical slot 1
DIVERGING_BLUE = "#256abf"
DIVERGING_RED = "#e34948"
DIVERGING_MID = "#f0efec"

MAX_BAR_CATEGORIES = 15


def _base_layout(title: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(color=PRIMARY_INK, size=16)),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=SECONDARY_INK, family="system-ui, -apple-system, 'Segoe UI', sans-serif"),
        xaxis=dict(gridcolor=GRIDLINE, linecolor=BASELINE, tickfont=dict(color=MUTED_INK)),
        yaxis=dict(gridcolor=GRIDLINE, linecolor=BASELINE, tickfont=dict(color=MUTED_INK)),
        margin=dict(l=40, r=20, t=50, b=40),
    )


def generate_visualizations(state: dict) -> dict:
    df = state["df"]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include="datetime").columns.tolist()

    figures: list[dict] = []

    for col in numeric_cols:
        fig = go.Figure(
            go.Histogram(x=df[col], marker=dict(color=BLUE), nbinsx=30)
        )
        fig.update_layout(**_base_layout(f"Distribution of {col}"))
        figures.append({"title": f"Distribution of {col}", "figure": fig})

    for col in categorical_cols:
        nunique = df[col].nunique()
        if nunique > MAX_BAR_CATEGORIES:
            continue
        counts = df[col].value_counts().head(MAX_BAR_CATEGORIES)
        fig = go.Figure(
            go.Bar(x=counts.index.astype(str), y=counts.values, marker=dict(color=BLUE))
        )
        fig.update_layout(**_base_layout(f"Counts by {col}"))
        figures.append({"title": f"Counts by {col}", "figure": fig})

    if datetime_cols and numeric_cols:
        date_col = datetime_cols[0]
        ordered = df[[date_col] + numeric_cols].dropna(subset=[date_col]).sort_values(date_col)
        for num_col in numeric_cols:
            fig = go.Figure(
                go.Scatter(
                    x=ordered[date_col],
                    y=ordered[num_col],
                    mode="lines",
                    line=dict(color=BLUE, width=2),
                )
            )
            fig.update_layout(**_base_layout(f"{num_col} over {date_col}"))
            figures.append({"title": f"{num_col} over {date_col}", "figure": fig})

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig = go.Figure(
            go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.columns.tolist(),
                zmin=-1,
                zmax=1,
                colorscale=[
                    [0.0, DIVERGING_BLUE],
                    [0.5, DIVERGING_MID],
                    [1.0, DIVERGING_RED],
                ],
                colorbar=dict(outlinewidth=0, tickfont=dict(color=MUTED_INK)),
            )
        )
        fig.update_layout(**_base_layout("Correlation heatmap"))
        figures.append({"title": "Correlation heatmap", "figure": fig})

    return {"figures": figures}
