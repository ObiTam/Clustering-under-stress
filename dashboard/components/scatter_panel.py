"""Scatter plot: the true/predicted/side-by-side colouring toggle, the plot card,
and its callback."""

import numpy as np
import plotly.graph_objects as go
from dash import dcc, html, no_update, Input, Output, State, ALL

import data_cache
import docs
import helper as cc
import ids
import theme
from components import help_panel

# Grid classes from assets/tooltips.css; "split" stacks back to one column on phones.
_SINGLE = "scatter-grid"
_SPLIT = "scatter-grid split"


def view_toggle():
    """Colouring toggle (true / predicted / both), shown at the top of the plot card."""
    return html.Div(style={"display": "flex", "alignItems": "center", "flexWrap": "wrap",
                           "gap": "10px", "marginBottom": "10px",
                           "paddingBottom": "10px",
                           "borderBottom": f"1px solid {theme.LINE}"}, children=[
        help_panel.section_label("COLOUR POINTS BY", docs.CONTROLS["view_mode"]),
        dcc.RadioItems(
            id=ids.VIEW_MODE,
            options=[{"label": " True labels", "value": "true"},
                     {"label": " Predicted labels", "value": "pred"},
                     {"label": " Side by side", "value": "both"}],
            value="true",
            inline=True,
            labelStyle={"fontSize": "13px", "marginRight": "16px", "cursor": "pointer"},
        ),
    ])


def graph_card():
    """The plot card, for the main column."""
    graph_style = {"height": "460px"}
    return html.Div(style=theme.CARD, children=[
        view_toggle(),
        html.Div(style={"display": "flex", "alignItems": "center",
                        "marginBottom": "2px"}, children=[
            html.Div(id=ids.SCATTER_CAPTION,
                     style={"fontSize": "13px", "fontWeight": 600}),
            help_panel.info(
                "Grey crosses are points the algorithm labelled as noise (-1). "
                "Drag to pan or rotate, scroll to zoom, and click a legend entry "
                "to hide that cluster. Side by side draws two plots, so each "
                "update takes a little longer."),
        ]),
        html.Div(id=ids.SCATTER_GRID, className=_SINGLE, children=[
            dcc.Loading(dcc.Graph(id=ids.SCATTER, config={"displModeBar": False},
                                  style=graph_style), type="dot", color=theme.ACCENT),
            html.Div(id=ids.SCATTER_PRED_WRAP, hidden=True, children=[
                dcc.Loading(dcc.Graph(id=ids.SCATTER_PRED, config={"displModeBar": False},
                                      style=graph_style), type="dot", color=theme.ACCENT),
            ]),
        ]),
    ])


def scatter_figure(X, labels, dim=2):
    """2D scatter, or a rotatable 3D scatter when dim == 3."""
    fig = go.Figure()
    is_3d = int(dim) == 3 and X.shape[1] >= 3

    # One trace per cluster, so the legend and colours follow the labelling.
    for lbl in np.unique(labels):
        mask = labels == lbl
        noise = int(lbl) == -1
        name = "noise (−1)" if noise else f"Cluster {int(lbl)}"
        col = theme.cluster_color(lbl)
        if is_3d:
            fig.add_trace(go.Scatter3d(
                x=X[mask, 0], y=X[mask, 1], z=X[mask, 2], mode="markers", name=name,
                marker=dict(size=2.6 if noise else 3.2, color=col,
                            opacity=0.55 if noise else 0.9,
                            symbol="x" if noise else "circle",
                            line=dict(width=0)),
                hoverinfo="skip" if noise else "all"))
        else:
            fig.add_trace(go.Scatter(
                x=X[mask, 0], y=X[mask, 1], mode="markers", name=name,
                marker=dict(size=6 if noise else 7, color=col,
                            opacity=1.0 if noise else 0.85,
                            symbol="x" if noise else "circle",
                            line=dict(width=0) if noise else dict(width=0.5, color="white")),
                hoverinfo="skip" if noise else "all"))

    common = dict(
        margin=dict(l=10, r=10, t=6, b=10),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11)),
        font=dict(family=theme.FONT, color=theme.INK, size=12),
    )
    if is_3d:
        axis = dict(showgrid=True, gridcolor="#e8eaf0", zeroline=False,
                    showbackground=True, backgroundcolor="#fbfbfd", title="")
        fig.update_layout(
            scene=dict(xaxis=axis, yaxis=dict(axis), zaxis=dict(axis),
                       aspectmode="data",  # keeps the true proportions of the geometry
                       camera=dict(eye=dict(x=1.45, y=1.45, z=0.85))),
            uirevision="keep-camera",   # preserve rotation across recomputes
            **common)
    else:
        fig.update_layout(
            plot_bgcolor="white",
            xaxis=dict(showgrid=True, gridcolor="#f0f1f5", zeroline=False),
            yaxis=dict(showgrid=True, gridcolor="#f0f1f5", zeroline=False,
                       scaleanchor="x", scaleratio=1),  # equal aspect in 2D
            uirevision="keep-zoom",
            **common)
    return fig


def register_callbacks(app):
    @app.callback(
        Output(ids.SCATTER, "figure"),
        Output(ids.SCATTER_PRED, "figure"),
        Output(ids.SCATTER_PRED_WRAP, "hidden"),
        Output(ids.SCATTER_GRID, "className"),
        Output(ids.SCATTER_CAPTION, "children"),
        Input(ids.FAMILY, "value"),
        Input({"type": ids.PARAM_TYPE, "key": ALL}, "value"),
        State({"type": ids.PARAM_TYPE, "key": ALL}, "id"),
        Input(ids.ALGORITHM, "value"),
        Input(ids.N_CLUSTERS, "value"),
        Input(ids.MIN_CLUSTER_SIZE, "value"),
        Input(ids.VIEW_MODE, "value"),
    )
    def update_scatter(family, param_values, param_ids, algorithm, k, mcs, view_mode):
        """Regenerate the dataset and redraw, colouring by true labels, predicted
        labels, or both in two plots side by side."""
        fam = cc.DATASET_FAMILIES[family]
        params = data_cache.params_from_slider_inputs(family, param_values, param_ids)
        k, mcs = data_cache.resolve_clustering_params(family, k, mcs)
        key = data_cache.params_key(params)

        X, y_true = data_cache.get_dataset(family, key)

        if view_mode == "true":
            fig = scatter_figure(X, y_true, dim=fam["dim"])
            caption = f"{fam['label']} — coloured by TRUE labels · {len(X)} points"
            # The second plot is hidden, so skip drawing it.
            return fig, no_update, True, _SINGLE, caption

        y_pred = data_cache.get_prediction(family, key, algorithm, k, mcs)
        found = cc.n_predicted_clusters(y_pred)
        if view_mode == "pred":
            fig = scatter_figure(X, y_pred, dim=fam["dim"])
            caption = (f"{fam['label']} — coloured by {algorithm} PREDICTIONS · "
                       f"{found} clusters found")
            return fig, no_update, True, _SINGLE, caption

        caption = (f"{fam['label']} — TRUE labels (left) vs {algorithm} PREDICTIONS "
                   f"(right) · {len(X)} points · {found} clusters found")
        return (scatter_figure(X, y_true, dim=fam["dim"]),
                scatter_figure(X, y_pred, dim=fam["dim"]),
                False, _SPLIT, caption)
