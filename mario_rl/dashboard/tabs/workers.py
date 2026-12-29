"""Workers metrics tab for the training dashboard."""

import time

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from mario_rl.dashboard.chart_helpers import COLORS
from mario_rl.dashboard.aggregators import sample_data
from mario_rl.dashboard.chart_helpers import GRID_STYLE
from mario_rl.dashboard.chart_helpers import DARK_LAYOUT
from mario_rl.dashboard.chart_helpers import RAW_DATA_OPACITY
from mario_rl.dashboard.chart_helpers import apply_smoothing
from mario_rl.dashboard.chart_helpers import hex_to_rgba
from mario_rl.dashboard.chart_helpers import make_heatmap

# Action names for Mario (SIMPLE_MOVEMENT: 7 actions)
ACTION_NAMES = ["NOOP", "→", "→A", "→B", "→AB", "A", "←"]


def detect_model_type(workers: dict[int, pd.DataFrame]) -> str:
    """Detect model type from available columns."""
    for df in workers.values():
        if len(df) > 0:
            cols = set(df.columns)
            # Dreamer-specific columns
            if "wm_loss" in cols or "actor_loss" in cols or "world_loss" in cols:
                return "dreamer"
            # DDQN-specific columns
            if "q_mean" in cols or "td_error" in cols:
                return "ddqn"
    return "unknown"


def render_workers_tab(workers: dict[int, pd.DataFrame]) -> None:
    """Render the workers tab."""
    if not workers:
        st.info("⏳ Waiting for worker data...")
        return

    # Detect model type
    model_type = detect_model_type(workers)

    # Summary table
    _render_summary_table(workers, model_type)
    st.divider()

    # Comparison charts
    colors = list(COLORS.values())

    # Row 1: Reward and Speed (common)
    col1, col2 = st.columns(2)
    with col1:
        _render_worker_chart(
            workers, "reward", "Rolling Avg Reward by Worker", colors, x_column="steps", show_legend=True
        )
    with col2:
        _render_worker_chart(workers, "speed", "Speed by Worker", colors, x_column="steps")

    # Row 2: Best X and Loss (common)
    col3, col4 = st.columns(2)
    with col3:
        _render_worker_chart(workers, "best_x_ever", "Best X Position by Worker", colors, x_column="steps")
    with col4:
        _render_worker_chart(workers, "loss", "Total Loss by Worker", colors, x_column="steps")

    # Row 3: Model-specific metrics
    col5, col6 = st.columns(2)
    if model_type == "dreamer":
        # Dreamer: World model and behavior losses
        with col5:
            _render_worker_chart(workers, "wm_loss", "World Model Loss by Worker", colors, x_column="steps")
        with col6:
            _render_worker_chart(workers, "behavior_loss", "Behavior Loss by Worker", colors, x_column="steps")
    else:
        # DDQN: Q-values and TD error
        with col5:
            _render_worker_chart(workers, "q_mean", "Q Mean by Worker", colors, x_column="steps")
        with col6:
            _render_worker_chart(workers, "td_error", "TD Error by Worker", colors, x_column="steps")

    # Row 4: Model-specific metrics (continued)
    col7, col8 = st.columns(2)
    if model_type == "dreamer":
        # Dreamer: Actor and Critic losses
        with col7:
            _render_worker_chart(workers, "actor_loss", "Actor Loss by Worker", colors, x_column="steps")
        with col8:
            _render_worker_chart(workers, "critic_loss", "Critic Loss by Worker", colors, x_column="steps")
    else:
        # DDQN: Epsilon and PER Beta
        with col7:
            _render_epsilon_chart(workers, colors)
        with col8:
            _render_beta_or_buffer_chart(workers, colors)

    # Row 5: Model-specific charts
    if model_type == "dreamer":
        col_e1, col_e2 = st.columns(2)
        # Dreamer: Reconstruction and SSIM (world model quality)
        with col_e1:
            _render_worker_chart(
                workers, "recon_loss", "Reconstruction Loss by Worker", colors, x_column="steps", key="recon_loss"
            )
        with col_e2:
            _render_worker_chart(workers, "ssim", "SSIM by Worker", colors, x_column="steps", key="ssim")

    # Row 5b: Replay buffer charts (DDQN only)
    if model_type != "dreamer":
        st.divider()
        st.subheader("🗄️ Replay Buffer Partitions")
        _render_protected_buffer_charts(workers, colors)

    # Row 6: Model-specific charts (continued)
    col_f1, col_f2 = st.columns(2)
    if model_type == "dreamer":
        # Dreamer: KL loss and Value estimates
        with col_f1:
            _render_worker_chart(workers, "kl_loss", "KL Divergence by Worker", colors, x_column="steps", key="kl_loss")
        with col_f2:
            _render_worker_chart(workers, "value_mean", "Value Mean by Worker", colors, x_column="steps")
    else:
        # DDQN: additional metrics if needed
        pass

    # Row 7: Entropy metrics
    col_g1, col_g2 = st.columns(2)
    if model_type == "dreamer":
        # Dreamer: Policy entropy (from actor loss)
        with col_g1:
            _render_worker_chart(
                workers, "entropy", "Policy Entropy (Actor)", colors, x_column="steps", key="dreamer_entropy"
            )
        with col_g2:
            _render_worker_chart(
                workers, "action_entropy", "Action Entropy (Empirical)", colors, x_column="steps", key="action_entropy"
            )
    else:
        # DDQN: Action entropy only
        with col_g1:
            _render_worker_chart(
                workers, "action_entropy", "Action Entropy (Empirical)", colors, x_column="steps", key="action_entropy"
            )
        with col_g2:
            pass

    # Row 8: Action distribution heatmap (common)
    col9, col10 = st.columns(2)
    with col9:
        _render_action_distribution_heatmap(workers)
    with col10:
        pass


def _render_summary_table(workers: dict[int, pd.DataFrame], model_type: str = "ddqn") -> None:
    """Render the worker summary table."""
    rows = []
    current_time = time.time()

    for wid, df in sorted(workers.items()):
        if len(df) == 0:
            continue
        latest = df.iloc[-1]
        best_x = latest.get("best_x_ever", latest.get("best_x", 0))

        # Calculate heartbeat status
        last_timestamp = latest.get("timestamp", 0)
        if last_timestamp > 0:
            seconds_since = int(current_time - last_timestamp)
            if seconds_since < 60:
                heartbeat = "💚"
            elif seconds_since < 120:
                heartbeat = "💛"
            else:
                heartbeat = "💔"
        else:
            heartbeat = "⚪"

        # Get level info
        level = latest.get("current_level", "?")
        if level == "?" and "world" in latest and "stage" in latest:
            level = f"{int(latest['world'])}-{int(latest['stage'])}"

        # Common columns
        row = {
            "Status": heartbeat,
            "Worker": f"W{wid}",
            "Level": level,
            "Episodes": int(latest.get("episodes", 0)),
            "Steps": int(latest.get("steps", 0)),
            "Best X": int(best_x) if pd.notna(best_x) else 0,
            "Reward": f"{latest.get('reward', 0):.1f}",
            "Speed": f"{latest.get('speed', 0):.2f}",
            "Loss": f"{latest.get('loss', 0):.3f}",
        }

        # Model-specific columns
        if model_type == "dreamer":
            row.update(
                {
                    "WM Loss": f"{latest.get('wm_loss', 0):.3f}",
                    "Recon": f"{latest.get('recon_loss', 0):.3f}",
                    "SSIM": f"{latest.get('ssim', 0):.3f}",
                    "Entropy": f"{latest.get('entropy', 0):.3f}",
                }
            )
        else:
            row.update(
                {
                    "ε": f"{latest.get('epsilon', 1.0):.3f}",
                    "Q Mean": f"{latest.get('q_mean', 0):.1f}",
                    "TD Err": f"{latest.get('td_error', 0):.3f}",
                }
            )
            # Buffer stats (DDQN only)
            buf_size = int(latest.get("buffer_size", 0))
            buf_neg = int(latest.get("buf_neg", 0))
            buf_pos = int(latest.get("buf_pos", 0))
            buf_diff = int(latest.get("buf_diff", 0))
            row.update(
                {
                    "📦 Buffer": buf_size if buf_size > 0 else "-",
                    "💀 Death": buf_neg if buf_neg > 0 else "-",
                    "🏁 Flag": buf_pos if buf_pos > 0 else "-",
                    "⚠ Hard": buf_diff if buf_diff > 0 else "-",
                }
            )

        # Common trailing columns
        row.update(
            {
                "Deaths": int(latest.get("deaths", 0)),
                "Flags": int(latest.get("flags", 0)),
                "Grads": int(latest.get("grads_sent", 0)),
            }
        )

        rows.append(row)

    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Status": st.column_config.TextColumn(
                    "Status",
                    help="💚 Healthy (<60s) | 💛 Stale (60-120s) | 💔 Crashed (>120s)",
                    width="small",
                ),
            },
        )


def _render_worker_chart(
    workers: dict[int, pd.DataFrame],
    column: str,
    title: str,
    colors: list[str],
    x_column: str = "steps",
    show_legend: bool = False,
    key: str | None = None,
) -> None:
    """Render a comparison chart for a single metric across workers."""
    # Check if any worker has this column
    has_data = any(len(df) > 0 and column in df.columns for df in workers.values())

    if not has_data:
        st.caption(f"📊 {title}")
        st.info(f"No data for '{column}' (metric not tracked in this run)")
        return

    # Use column name as key if not provided
    chart_key = key or f"worker_chart_{column}"

    # Log scale toggle using a small toggle in the title row
    log_scale = st.toggle("📈", key=f"{chart_key}_log", help="Log Y scale")

    smoothing = st.session_state.get("chart_smoothing", 0.0)
    fig = go.Figure()

    for i, (wid, df) in enumerate(sorted(workers.items())):
        if len(df) > 0 and column in df.columns:
            x = df.get(x_column, range(len(df)))
            color = colors[i % len(colors)]

            if smoothing > 0:
                # Raw data (faded)
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=df[column],
                        name=f"W{wid} (raw)",
                        line={"color": hex_to_rgba(color, RAW_DATA_OPACITY), "width": 1},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                # Smoothed data
                y_smooth = apply_smoothing(df[column], smoothing)
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y_smooth,
                        name=f"W{wid}",
                        line={"color": color, "width": 1.5},
                        opacity=0.8,
                    )
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=df[column],
                        name=f"W{wid}",
                        line={"color": color, "width": 1.5},
                        opacity=0.8,
                    )
                )

    x_title = "Episode" if x_column == "episodes" else "Steps"
    y_type = "log" if log_scale else "linear"
    fig.update_layout(
        title={"text": title, "font": {"size": 12}},
        height=280,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        **DARK_LAYOUT,
        xaxis=dict(title=x_title, **GRID_STYLE),
        yaxis=dict(type=y_type, **GRID_STYLE),
        showlegend=show_legend,
    )

    if show_legend:
        fig.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.02})

    st.plotly_chart(fig, use_container_width=True, key=chart_key)


def _render_epsilon_chart(workers: dict[int, pd.DataFrame], colors: list[str]) -> None:
    """Render epsilon decay chart by worker."""
    smoothing = st.session_state.get("chart_smoothing", 0.0)
    fig = go.Figure()

    for i, (wid, df) in enumerate(sorted(workers.items())):
        if len(df) > 0 and "epsilon" in df.columns:
            x_axis = df["steps"] if "steps" in df.columns else df.get("episodes", range(len(df)))
            color = colors[i % len(colors)]

            if smoothing > 0:
                # Raw data (faded)
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=df["epsilon"],
                        name=f"W{wid} (raw)",
                        line={"color": hex_to_rgba(color, RAW_DATA_OPACITY), "width": 1},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                # Smoothed data
                y_smooth = apply_smoothing(df["epsilon"], smoothing)
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=y_smooth,
                        name=f"W{wid}",
                        line={"color": color, "width": 1.5},
                        opacity=0.8,
                    )
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=df["epsilon"],
                        name=f"W{wid}",
                        line={"color": color, "width": 1.5},
                        opacity=0.8,
                    )
                )

    fig.update_layout(
        title="Epsilon by Worker (vs Steps)",
        height=280,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        **DARK_LAYOUT,
        xaxis=dict(title="Steps", **GRID_STYLE),
        yaxis=dict(title="ε", range=[0, 1.05], **GRID_STYLE),
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_beta_or_buffer_chart(workers: dict[int, pd.DataFrame], colors: list[str]) -> None:
    """Render PER beta chart (or fallback to buffer size)."""
    smoothing = st.session_state.get("chart_smoothing", 0.0)
    fig = go.Figure()
    has_beta = False

    for i, (wid, df) in enumerate(sorted(workers.items())):
        if len(df) > 0 and "per_beta" in df.columns:
            has_beta = True
            x_axis = df["steps"] if "steps" in df.columns else df.get("episodes", range(len(df)))
            color = colors[i % len(colors)]

            if smoothing > 0:
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=df["per_beta"],
                        name=f"W{wid} (raw)",
                        line={"color": hex_to_rgba(color, RAW_DATA_OPACITY), "width": 1},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                y_smooth = apply_smoothing(df["per_beta"], smoothing)
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=y_smooth,
                        name=f"W{wid}",
                        line={"color": color, "width": 1.5},
                        opacity=0.8,
                    )
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=df["per_beta"],
                        name=f"W{wid}",
                        line={"color": color, "width": 1.5},
                        opacity=0.8,
                    )
                )

    if has_beta:
        fig.update_layout(
            title="PER Beta by Worker (vs Steps)",
            height=280,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            **DARK_LAYOUT,
            xaxis=dict(title="Steps", **GRID_STYLE),
            yaxis=dict(title="β", range=[0, 1.05], **GRID_STYLE),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Fallback to buffer size
        fig = go.Figure()
        for i, (wid, df) in enumerate(sorted(workers.items())):
            if len(df) > 0 and "buffer_size" in df.columns:
                color = colors[i % len(colors)]
                x_axis = df.get("episodes", range(len(df)))

                if smoothing > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=x_axis,
                            y=df["buffer_size"],
                            name=f"W{wid} (raw)",
                            line={"color": hex_to_rgba(color, RAW_DATA_OPACITY), "width": 1},
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                    y_smooth = apply_smoothing(df["buffer_size"], smoothing)
                    fig.add_trace(
                        go.Scatter(
                            x=x_axis,
                            y=y_smooth,
                            name=f"W{wid}",
                            line={"color": color, "width": 1.5},
                            opacity=0.8,
                        )
                    )
                else:
                    fig.add_trace(
                        go.Scatter(
                            x=x_axis,
                            y=df["buffer_size"],
                            name=f"W{wid}",
                            line={"color": color, "width": 1.5},
                            opacity=0.8,
                        )
                    )

        fig.update_layout(
            title="Buffer Size by Worker",
            height=280,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            **DARK_LAYOUT,
            xaxis=dict(title="Episode", **GRID_STYLE),
            yaxis=dict(**GRID_STYLE),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)


def _render_protected_buffer_charts(workers: dict[int, pd.DataFrame], colors: list[str]) -> None:
    """Render charts for the four replay buffer partitions (main, negative, positive, difficult)."""
    # Check if any worker has protected buffer data
    has_protected_data = any(
        len(df) > 0 and any(col in df.columns for col in ["buf_neg", "buf_pos", "buf_diff"]) for df in workers.values()
    )

    if not has_protected_data:
        st.info("⏳ Protected buffer tracking not yet available...")
        return

    smoothing = st.session_state.get("chart_smoothing", 0.0)

    # Create 4 columns for the buffer charts
    col1, col2, col3, col4 = st.columns(4)

    # Helper function to add traces with optional smoothing
    def add_worker_trace(fig: go.Figure, df: pd.DataFrame, column: str, color: str, wid: int) -> None:
        x_axis = df["steps"] if "steps" in df.columns else range(len(df))
        if smoothing > 0:
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=df[column],
                    name=f"W{wid} (raw)",
                    line={"color": hex_to_rgba(color, RAW_DATA_OPACITY), "width": 1},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            y_smooth = apply_smoothing(df[column], smoothing)
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=y_smooth,
                    name=f"W{wid}",
                    line={"color": color, "width": 1.5},
                    opacity=0.8,
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=df[column],
                    name=f"W{wid}",
                    line={"color": color, "width": 1.5},
                    opacity=0.8,
                )
            )

    # Main buffer (buffer_size)
    with col1:
        fig = go.Figure()
        for i, (wid, df) in enumerate(sorted(workers.items())):
            if len(df) > 0 and "buffer_size" in df.columns:
                add_worker_trace(fig, df, "buffer_size", colors[i % len(colors)], wid)
        fig.update_layout(
            title="📦 Main Buffer",
            height=220,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            **DARK_LAYOUT,
            xaxis=dict(title="Steps", **GRID_STYLE),
            yaxis=dict(title="Size", **GRID_STYLE),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, key="buf_main")

    # Negative buffer (deaths)
    with col2:
        fig = go.Figure()
        for i, (wid, df) in enumerate(sorted(workers.items())):
            if len(df) > 0 and "buf_neg" in df.columns:
                add_worker_trace(fig, df, "buf_neg", colors[i % len(colors)], wid)
        fig.update_layout(
            title="💀 Death Buffer",
            height=220,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            **DARK_LAYOUT,
            xaxis=dict(title="Steps", **GRID_STYLE),
            yaxis=dict(title="Size", **GRID_STYLE),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, key="buf_neg")

    # Positive buffer (flags)
    with col3:
        fig = go.Figure()
        for i, (wid, df) in enumerate(sorted(workers.items())):
            if len(df) > 0 and "buf_pos" in df.columns:
                add_worker_trace(fig, df, "buf_pos", colors[i % len(colors)], wid)
        fig.update_layout(
            title="🏁 Flag Buffer",
            height=220,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            **DARK_LAYOUT,
            xaxis=dict(title="Steps", **GRID_STYLE),
            yaxis=dict(title="Size", **GRID_STYLE),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, key="buf_pos")

    # Difficult buffer (hard sections passed)
    with col4:
        fig = go.Figure()
        for i, (wid, df) in enumerate(sorted(workers.items())):
            if len(df) > 0 and "buf_diff" in df.columns:
                add_worker_trace(fig, df, "buf_diff", colors[i % len(colors)], wid)
        fig.update_layout(
            title="⚠️ Hard Section Buffer",
            height=220,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            **DARK_LAYOUT,
            xaxis=dict(title="Steps", **GRID_STYLE),
            yaxis=dict(title="Size", **GRID_STYLE),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, key="buf_diff")

    # Summary bar chart showing current buffer sizes per worker
    st.caption("📊 Current Buffer Sizes by Worker")
    _render_buffer_summary_barchart(workers, colors)


def _render_buffer_summary_barchart(workers: dict[int, pd.DataFrame], colors: list[str]) -> None:
    """Render grouped bar chart showing current buffer sizes per worker."""
    worker_ids = []
    main_sizes = []
    neg_sizes = []
    pos_sizes = []
    diff_sizes = []

    for wid, df in sorted(workers.items()):
        if len(df) > 0:
            latest = df.iloc[-1]
            worker_ids.append(f"W{wid}")
            main_sizes.append(int(latest.get("buffer_size", 0)))
            neg_sizes.append(int(latest.get("buf_neg", 0)))
            pos_sizes.append(int(latest.get("buf_pos", 0)))
            diff_sizes.append(int(latest.get("buf_diff", 0)))

    if not worker_ids:
        return

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="📦 Main Buffer",
            x=worker_ids,
            y=main_sizes,
            marker_color=COLORS["blue"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="💀 Death Buffer",
            x=worker_ids,
            y=neg_sizes,
            marker_color=COLORS["red"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="🏁 Flag Buffer",
            x=worker_ids,
            y=pos_sizes,
            marker_color=COLORS["green"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="⚠️ Hard Section Buffer",
            x=worker_ids,
            y=diff_sizes,
            marker_color=COLORS["yellow"],
        )
    )

    fig.update_layout(
        barmode="group",
        height=250,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        **DARK_LAYOUT,
        xaxis=dict(title="Worker", **GRID_STYLE),
        yaxis=dict(title="Transitions", **GRID_STYLE),
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )

    st.plotly_chart(fig, use_container_width=True, key="buf_summary")


def _render_action_entropy_chart(workers: dict[int, pd.DataFrame], colors: list[str]) -> None:
    """Render action entropy chart by worker."""
    fig = go.Figure()
    has_data = False

    for i, (wid, df) in enumerate(sorted(workers.items())):
        if len(df) > 0 and "action_entropy" in df.columns:
            has_data = True
            x_axis = df["steps"] if "steps" in df.columns else df.get("episodes", range(len(df)))
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=df["action_entropy"],
                    name=f"W{wid}",
                    line={"color": colors[i % len(colors)], "width": 1.5},
                    opacity=0.8,
                )
            )

    if has_data:
        fig.update_layout(
            title="Action Entropy by Worker (0=deterministic, 1=uniform)",
            height=280,
            margin={"l": 0, "r": 0, "t": 30, "b": 0},
            **DARK_LAYOUT,
            xaxis=dict(title="Steps", **GRID_STYLE),
            yaxis=dict(title="Entropy", range=[0, 1.05], **GRID_STYLE),
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("⏳ Action entropy tracking not yet available...")


def _render_action_distribution_heatmap(workers: dict[int, pd.DataFrame]) -> None:
    """Render action distribution heatmap over time."""
    # Collect all action_dist data with timestamps
    all_action_data = []
    for _wid, df in sorted(workers.items()):
        if len(df) > 0 and "action_dist" in df.columns:
            for idx, row in df.iterrows():
                dist_str = row.get("action_dist", "")
                if dist_str and isinstance(dist_str, str):
                    try:
                        pcts = [float(p) for p in dist_str.split(",")]
                        if len(pcts) == 12:
                            steps = row.get("steps", idx)
                            all_action_data.append((steps, pcts))
                    except (ValueError, TypeError):
                        pass

    if all_action_data:
        # Sort by steps and sample
        all_action_data.sort(key=lambda x: x[0])
        sampled_data = sample_data(all_action_data, max_points=50)

        # Build heatmap matrix
        x_labels = [f"{int(d[0] // 1000)}k" for d in sampled_data]
        num_actions = len(sampled_data[0][1]) if sampled_data else len(ACTION_NAMES)
        z_data = [[d[1][action_idx] for d in sampled_data] for action_idx in range(num_actions)]
        y_labels = ACTION_NAMES[:num_actions]

        fig = make_heatmap(
            z_data=z_data,
            x_labels=x_labels,
            y_labels=y_labels,
            title="Action Distribution Over Time (%)",
            height=280,
        )
        fig.update_layout(xaxis={"title": "Steps"})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("⏳ Action distribution tracking not yet available...")
