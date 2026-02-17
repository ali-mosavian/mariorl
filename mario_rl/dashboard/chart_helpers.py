"""Common chart styling and helper functions for the dashboard."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Color palette (Catppuccin Mocha)
COLORS = {
    "red": "#f38ba8",
    "green": "#a6e3a1",
    "blue": "#89b4fa",
    "yellow": "#f9e2af",
    "peach": "#fab387",
    "mauve": "#cba6f7",
    "teal": "#94e2d5",
    "sky": "#89dceb",
}

# Raw data opacity when smoothing is applied
RAW_DATA_OPACITY = 0.25


def apply_smoothing(
    data: pd.Series | np.ndarray | list,
    smoothing: float,
) -> np.ndarray:
    """
    Apply exponential moving average smoothing to data (wandb-style).

    Args:
        data: Input data series
        smoothing: Smoothing factor from 0 (no smoothing) to 1 (maximum smoothing).
                   0 returns the original data unchanged.
                   Higher values = more smoothing (larger effective window).

    Returns:
        Smoothed data as numpy array
    """
    if smoothing <= 0:
        return np.asarray(data)

    # Clamp smoothing to valid range [0, 0.999]
    weight = min(smoothing, 0.999)

    arr = np.asarray(data, dtype=np.float64)
    result = np.zeros_like(arr)

    if len(arr) == 0:
        return result

    # Initialize with first value
    result[0] = arr[0]

    # Apply EMA: smoothed[i] = weight * smoothed[i-1] + (1 - weight) * raw[i]
    for i in range(1, len(arr)):
        if np.isnan(arr[i]):
            result[i] = result[i - 1]
        else:
            result[i] = weight * result[i - 1] + (1 - weight) * arr[i]

    return result


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert hex color to rgba string."""
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# Common layout settings for dark theme
DARK_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
}

GRID_STYLE = {"gridcolor": "#313244"}


def apply_dark_style(fig: go.Figure, height: int = 280, margin: dict | None = None) -> go.Figure:
    """Apply standard dark styling to a figure."""
    if margin is None:
        margin = {"l": 0, "r": 0, "t": 30, "b": 0}

    fig.update_layout(
        height=height,
        **DARK_LAYOUT,
        xaxis=dict(**GRID_STYLE),
        yaxis=dict(**GRID_STYLE),
        margin=margin,
    )
    return fig


def make_metric_chart(
    df: pd.DataFrame,
    metrics: list[tuple[str, str, str]],
    title: str,
    height: int = 280,
    x_col: str | None = None,
    smoothing: float = 0.0,
) -> go.Figure:
    """
    Create a line chart for multiple metrics with optional smoothing.

    When smoothing > 0, shows both raw data (faded) and smoothed data (solid),
    similar to Weights & Biases (wandb).

    Args:
        df: DataFrame with the data
        metrics: List of (column_name, display_name, color) tuples
        title: Chart title
        height: Chart height in pixels
        x_col: Column to use for x-axis (None for index)
        smoothing: Smoothing factor 0-1 (0 = no smoothing, higher = more smoothing)
    """
    fig = go.Figure()

    for col, name, color in metrics:
        if col in df.columns:
            x = df[x_col] if x_col and x_col in df.columns else df.index
            y_raw = df[col]

            if smoothing > 0:
                # Add raw data as faded line
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y_raw,
                        name=f"{name} (raw)",
                        line={"color": hex_to_rgba(color, RAW_DATA_OPACITY), "width": 1},
                        mode="lines",
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                # Add smoothed data as solid line
                y_smooth = apply_smoothing(y_raw, smoothing)
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y_smooth,
                        name=name,
                        line={"color": color, "width": 2},
                        mode="lines",
                    )
                )
            else:
                # No smoothing - just show raw data
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y_raw,
                        name=name,
                        line={"color": color, "width": 2},
                        mode="lines",
                    )
                )

    fig.update_layout(
        title=title,
        height=height,
        **DARK_LAYOUT,
        xaxis=dict(**GRID_STYLE),
        yaxis=dict(**GRID_STYLE),
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        showlegend=True,
    )

    return fig


def make_heatmap(
    z_data: list[list[float]],
    x_labels: list[str],
    y_labels: list[str],
    title: str,
    height: int = 250,
    colorscale: str = "Viridis",
    show_scale: bool = False,
) -> go.Figure:
    """Create a heatmap with standard styling."""
    fig = go.Figure(
        data=go.Heatmap(
            z=z_data,
            x=x_labels,
            y=y_labels,
            colorscale=colorscale,
            showscale=show_scale,
            hovertemplate="%{y}<br>%{x}<br>%{z:.1f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title,
        height=height,
        **DARK_LAYOUT,
        xaxis=dict(**GRID_STYLE),
        yaxis=dict(**GRID_STYLE),
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
    )

    return fig


def make_bar_chart(
    x: list,
    y: list,
    title: str,
    height: int = 250,
    color: str = COLORS["blue"],
    orientation: str = "v",
    x_title: str = "",
    y_title: str = "",
) -> go.Figure:
    """Create a bar chart with standard styling.

    For vertical (default): x=categories, y=values (bar heights)
    For horizontal: x=values (bar lengths), y=categories
    """
    fig = go.Figure(data=go.Bar(x=x, y=y, orientation=orientation, marker_color=color))

    fig.update_layout(
        title=title,
        height=height,
        **DARK_LAYOUT,
        xaxis=dict(title=x_title, **GRID_STYLE),
        yaxis=dict(title=y_title, **GRID_STYLE),
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
    )

    return fig


def make_dual_axis_chart(
    x: list[str],
    y1: list[float],
    y2: list[float],
    name1: str,
    name2: str,
    title: str,
    y1_title: str = "",
    y2_title: str = "",
    color1: str = COLORS["red"],
    color2: str = COLORS["green"],
    height: int = 250,
    y1_extra: list[float] | None = None,
    name1_extra: str = "",
    color1_extra: str = COLORS["peach"],
    smoothing: float = 0.0,
) -> go.Figure:
    """Create a dual Y-axis line chart with optional extra series on y1 and smoothing."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if smoothing > 0:
        # Raw data traces (faded)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y1,
                name=f"{name1} (raw)",
                line={"color": hex_to_rgba(color1, RAW_DATA_OPACITY), "width": 1},
                showlegend=False,
                hoverinfo="skip",
            ),
            secondary_y=False,
        )
        # Smoothed data trace
        y1_smooth = apply_smoothing(y1, smoothing)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y1_smooth,
                name=name1,
                line={"color": color1, "width": 2},
                hovertemplate=f"{name1}: %{{y:.2f}}<extra></extra>",
            ),
            secondary_y=False,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y1,
                name=name1,
                line={"color": color1, "width": 2},
                hovertemplate=f"{name1}: %{{y:.2f}}<extra></extra>",
            ),
            secondary_y=False,
        )

    # Optional extra series on y1 axis (e.g., timeouts alongside deaths)
    if y1_extra is not None:
        if smoothing > 0:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y1_extra,
                    name=f"{name1_extra} (raw)",
                    line={"color": hex_to_rgba(color1_extra, RAW_DATA_OPACITY), "width": 1, "dash": "dot"},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                secondary_y=False,
            )
            y1_extra_smooth = apply_smoothing(y1_extra, smoothing)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y1_extra_smooth,
                    name=name1_extra,
                    line={"color": color1_extra, "width": 2, "dash": "dot"},
                    hovertemplate=f"{name1_extra}: %{{y:.2f}}<extra></extra>",
                ),
                secondary_y=False,
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y1_extra,
                    name=name1_extra,
                    line={"color": color1_extra, "width": 2, "dash": "dot"},
                    hovertemplate=f"{name1_extra}: %{{y:.2f}}<extra></extra>",
                ),
                secondary_y=False,
            )

    if smoothing > 0:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y2,
                name=f"{name2} (raw)",
                line={"color": hex_to_rgba(color2, RAW_DATA_OPACITY), "width": 1},
                showlegend=False,
                hoverinfo="skip",
            ),
            secondary_y=True,
        )
        y2_smooth = apply_smoothing(y2, smoothing)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y2_smooth,
                name=name2,
                line={"color": color2, "width": 2},
                hovertemplate=f"{name2}: %{{y:.1f}}%<extra></extra>",
            ),
            secondary_y=True,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y2,
                name=name2,
                line={"color": color2, "width": 2},
                hovertemplate=f"{name2}: %{{y:.1f}}%<extra></extra>",
            ),
            secondary_y=True,
        )

    # Calculate ranges - include y1_extra in range calculation
    all_y1 = list(y1) + (list(y1_extra) if y1_extra else [])
    y1_max = max(all_y1) * 1.1 if all_y1 and max(all_y1) > 0 else 1
    y2_max = max(y2) * 1.1 if y2 and max(y2) > 0 else 100

    fig.update_layout(
        title=title,
        height=height,
        **DARK_LAYOUT,
        xaxis=dict(**GRID_STYLE),
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        showlegend=True,
    )

    fig.update_yaxes(
        title_text=y1_title,
        secondary_y=False,
        gridcolor="#313244",
        range=[0, y1_max],
        title_font={"color": color1},
    )
    fig.update_yaxes(
        title_text=y2_title,
        secondary_y=True,
        gridcolor="#313244",
        range=[0, y2_max],
        title_font={"color": color2},
    )

    return fig


def make_box_plot(
    data_by_category: dict[str, list[float]],
    title: str,
    y_title: str = "",
    height: int = 300,
    color: str = COLORS["green"],
    line_color: str = COLORS["teal"],
) -> go.Figure:
    """Create a box plot for multiple categories."""
    fig = go.Figure()

    for category, values in data_by_category.items():
        if values:
            fig.add_trace(
                go.Box(
                    y=values,
                    name=category,
                    boxpoints="outliers",
                    marker_color=color,
                    line_color=line_color,
                )
            )

    fig.update_layout(
        title=title,
        yaxis_title=y_title,
        height=height,
        **DARK_LAYOUT,
        xaxis=dict(**GRID_STYLE),
        yaxis=dict(**GRID_STYLE),
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        showlegend=False,
    )

    return fig
