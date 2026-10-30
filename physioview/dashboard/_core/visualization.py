"""
Visualization utilities for the PhysioView Dashboard.

This module provides functions for generating table and figure components
for the dashboard UI.

All functions in this module are intended for internal use by the dashboard
and should not be called directly from external code.
"""

from typing import Optional, Tuple
from dash import html
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go

def _cardiac_summary_table(
    sqa_df: pd.DataFrame,
    duration: float,
    windowed: bool = True,
    window_size: int = 60
) -> Tuple[dbc.Table, list]:
    """Display the cardiac SQA summary table."""
    valid_df = sqa_df[sqa_df.Invalid != 1].copy().reset_index(drop = True)
    n_segments = sqa_df['Segment'].max()
    invalid_n = len(sqa_df.loc[sqa_df['Invalid'] == 1])
    invalid_prop = f'{(invalid_n / n_segments) * 100:.2f}%'
    avg_missing = sqa_df['% Missing'].mean()
    avg_missing = f'{0 if pd.isna(avg_missing) else avg_missing:.2f}%'
    avg_artifact = sqa_df['% Artifact'].mean()
    avg_artifact = f'{0 if pd.isna(avg_artifact) else avg_artifact:.2f}%'

    if valid_df.empty:
        avg_hr = 'N/A'
        avg_beats = 'N/A'
    else:
        avg_beats = valid_df['N Detected'].mean()
        if windowed:
            avg_hr = f'{(avg_beats / window_size) * 60:.2f}'
        else:
            total_beats = valid_df['N Detected'].sum()
            avg_hr = f'{(total_beats / duration) * 60:.2f}'

    # Build summary table data
    if not windowed:
        missing_n = sqa_df['N Missing'].mean()
        artifact_n = sqa_df['N Artifact'].mean()
        data = [
            ('Average Heart Rate (bpm)', f'{avg_hr}'),
            ('Average N Detected Beats/Segment',
             f'{avg_beats:.2f}' if isinstance(avg_beats, (int, float))
             else f'{avg_beats}'),
            ('Average N Missing Beats/Segment', f'{missing_n:.2f}'),
            ('Average N Artifactual Beats/Segment', f'{artifact_n:.2f}'),
            ('% Invalid Segments', invalid_prop),
            ('Average % Missing Beats/Segment', avg_missing),
            ('Average % Artifactual Beats/Segment', avg_artifact),
        ]
    else:
        missing_n = len(sqa_df.loc[sqa_df['N Missing'] > 0])
        artifact_n = len(sqa_df.loc[sqa_df['N Artifact'] > 0])
        data = [
            ('Average Heart Rate (bpm)', f'{avg_hr}'),
            ('Segments with Missing Beats', missing_n),
            ('Segments with Artifactual Beats', artifact_n),
            ('Segments with Invalid Beats', invalid_n),
            ('% Invalid Segments', invalid_prop),
            ('Average % Missing Beats/Segment', avg_missing),
            ('Average % Artifactual Beats/Segment', avg_artifact),
        ]

    # Wrap in a dbc.Table
    rows = [
        html.Tr([
            html.Td(label),
            html.Td(value)
        ]) for label, value in data
    ]
    table = dbc.Table(
        rows,
        className = 'segmentTable',
        striped = False,
        bordered = False,
        hover = False
    )

    return table, data

def _eda_summary_table(
    sqa_df: pd.DataFrame,
    tonic_scl: np.ndarray
) -> Tuple[dbc.Table, list]:
    """Display the EDA SQA summary table."""
    # SCR peaks are already counted per segment during signal quality
    # assessment, using the same segmentation as the rest of the workflow.
    if 'N SCRs' in sqa_df.columns:
        avg_scr_seg = round(float(sqa_df['N SCRs'].mean()), 2)
    else:
        avg_scr_seg = 'N/A'

    med_scl = round(np.median(tonic_scl), 2)
    invalid_n = len(sqa_df.loc[sqa_df['N Invalid'] > 0])
    invalid_prop = '{0:.2f}%'.format(sqa_df['% Invalid'].mean())
    oor_prop = '{0:.2f}%'.format(sqa_df['% Out of Range'].mean())
    excess_slope_prop = '{0:.2f}%'.format(sqa_df['% Excessive Slope'].mean())
    temp_oor_mean = sqa_df['% Temp Out of Range'].mean()
    if pd.isna(temp_oor_mean):
        temp_oor_prop = 'N/A'
    else:
        temp_oor_prop = f'{temp_oor_mean:.2f}%'

    # Build summary table data
    data = [
        ('Median Tonic SCL', med_scl),
        ('Average SCR Peaks/Segment', avg_scr_seg),
        ('Segments with Invalid Data', invalid_n),
        ('Average % Invalid Data', invalid_prop),
        ('Average % Out of Range', oor_prop),
        ('Average % Excessive Slope', excess_slope_prop),
        ('Average % Temp Out of Range', temp_oor_prop)
    ]

    # Wrap in a dbc.Table
    rows = [
        html.Tr([
            html.Td(label),
            html.Td(value)
        ]) for label, value in data
    ]
    table = dbc.Table(
        rows,
        className = 'segmentTable',
        striped = False,
        bordered = False,
        hover = False
    )

    return table, data

def _blank_fig(context) -> go.Figure:
    """Display the default blank figure."""
    fig = go.Figure(go.Scatter(x = [], y = []))
    fig.update_layout(template = None,
                      paper_bgcolor = 'rgba(0, 0, 0, 0)',
                      plot_bgcolor = 'rgba(0, 0, 0, 0)')
    fig.update_xaxes(showgrid = False,
                     showticklabels = False,
                     zeroline = False)
    fig.update_yaxes(showgrid = False,
                     showticklabels = False,
                     zeroline = False)
    if context == 'pending':
        fig.add_annotation(text = '<i>Input participant data to view...</i>',
                           xref = 'paper', yref = 'paper',
                           font = dict(family = 'Poppins',
                                       size = 14,
                                       color = '#3a4952'),
                           x = 0.5, y = 0.5, showarrow = False)
    if context == 'none':
        fig.add_annotation(text = '<i>No data to view.</i>',
                           xref = 'paper', yref = 'paper',
                           font = dict(family = 'Poppins',
                                       size = 14,
                                       color = '#3a4952'),
                           x = 0.5, y = 0.5, showarrow = False)
    return fig

def _highlight_ectopic_beats(
    fig: go.Figure,
    ectopic_x: np.ndarray,
    border_color: str = '#55475f'
) -> go.Figure:
    """Show potential ectopic beats as artifact markers with a
    different-color border, in their own trace. Ectopic beats are removed
    from the artifact trace, which is hidden from the legend if no other
    artifacts remain."""
    artifact_trace = next(
        (t for t in fig.data if t.name == 'Potential Artifact'), None)
    if artifact_trace is None or artifact_trace.x is None:
        return fig
    x = np.asarray(artifact_trace.x)
    y = np.asarray(artifact_trace.y)
    is_ectopic = pd.Series(x).isin(pd.Series(ectopic_x)).to_numpy()
    if not is_ectopic.any():
        return fig
    fig.add_trace(go.Scatter(
        x = x[is_ectopic],
        y = y[is_ectopic],
        name = 'Potential Ectopic Beat',
        mode = 'markers',
        showlegend = True,
        marker = dict(color = artifact_trace.marker.color,
                      size = artifact_trace.marker.size,
                      line = dict(color = border_color, width = 2)),
        hovertemplate = '<b>Potential Ectopic Beat</b><extra></extra>',
        xaxis = artifact_trace.xaxis,
        yaxis = artifact_trace.yaxis))

    # Keep only the remaining (non-ectopic) beats in the artifact trace
    artifact_trace.x = x[~is_ectopic]
    artifact_trace.y = y[~is_ectopic]
    artifact_trace.showlegend = bool((~is_ectopic).any())

    # Place the ectopic trace right after the artifact trace in the legend
    traces = list(fig.data)
    ectopic_trace = traces.pop()
    traces.insert(traces.index(artifact_trace) + 1, ectopic_trace)
    fig.data = traces
    return fig

def _label_ectopic_ibis(
    fig: go.Figure,
    ectopic_x: np.ndarray,
    shorter_pct: np.ndarray
) -> go.Figure:
    """Add how much shorter (%) each potential ectopic beat's IBI is than the
    preceding IBI to its IBI hover label."""
    ibi_trace = next((t for t in fig.data if t.name == 'IBI'), None)
    if ibi_trace is None or ibi_trace.x is None or len(ectopic_x) == 0:
        return fig

    pct = pd.Series(np.asarray(shorter_pct), index = pd.Index(ectopic_x))
    pct = pct[~pct.index.duplicated()]
    x = pd.Series(np.asarray(ibi_trace.x))
    labels = x.map(pct).map(
        lambda p: f'<br>{p:.1f}% shorter' if pd.notna(p) else '')
    if (labels == '').all():
        return fig
    ibi_trace.customdata = labels.to_numpy()
    ibi_trace.hovertemplate = \
        '<b>IBI</b>: %{y:.2f} ms%{customdata}<extra></extra>'
    return fig

def _localize_fig_times(fig: go.Figure, tz: str) -> go.Figure:
    """Convert a figure's UTC datetime x-values and x-axis ranges to the
    given IANA time zone (e.g., 'America/New_York') for display."""
    def __to_tz(x) -> np.ndarray:
        ts = pd.Series(pd.to_datetime(np.asarray(x), errors = 'coerce'))
        return ts.dt.tz_localize('UTC').dt.tz_convert(tz) \
            .dt.tz_localize(None).to_numpy()

    for trace in fig.data:
        if trace.x is not None and len(trace.x) > 0:
            trace.x = __to_tz(trace.x)
    for ax in [k for k in fig.layout if k.startswith('xaxis')]:
        rng = fig.layout[ax].range
        if rng is not None:
            fig.layout[ax].range = [
                pd.Timestamp(t).isoformat() for t in __to_tz(rng)]
    return fig

def _utc_offset_label(times, tz: str) -> str:
    """Label the UTC offset(s) of UTC datetimes in the given IANA time zone,
    e.g., 'UTC-5', 'UTC+5:30', or 'UTC-5 / UTC-4' if they span a daylight
    saving time change."""
    ts = pd.Series(pd.to_datetime(np.asarray(times), errors = 'coerce')) \
        .dropna().dt.tz_localize('UTC').dt.tz_convert(tz)
    labels = []
    for t in ts:
        mins = int(t.utcoffset().total_seconds() // 60)
        h, m = divmod(abs(mins), 60)
        label = 'UTC' if mins == 0 else \
            f'UTC{"+" if mins > 0 else "-"}{h}' + (f':{m:02d}' if m else '')
        if label not in labels:
            labels.append(label)
    return ' / '.join(labels)

def _blank_table() -> dbc.Table:
    """Display the default blank table."""
    summary = pd.DataFrame({
        'Metric': [
            'Average Heart Rate (bpm)',
            'Segments with Missing Beats',
            'Segments with Artifactual Beats',
            'Segments with Invalid Beats',
            '% Invalid Data',
            'Average % Missing Beats/Segment',
            'Average % Artifactual Beats/Segment'
        ],
        'Value': ['N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A']
    })

    # Generate table with headers
    table = dbc.Table.from_dataframe(
        summary,
        index = False,
        className = 'segmentTable',
        striped = False,
        hover = False,
        bordered = False
    )
    # Remove the header row (Thead)
    table.children = [child for child in table.children if not isinstance(child, html.Thead)]
    return table