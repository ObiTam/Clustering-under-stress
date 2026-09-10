"""Clustering picker: algorithm choice, cluster count k, and min cluster size."""

from dash import dcc, html, Input, Output

import helper as cc
import ids
import theme

# Algorithms that take a cluster count k vs. those that take a min cluster size.
K_BASED_ALGORITHMS = {"KMeans", "Spectral", "Agglomerative", "GMM"}


def layout():
    return html.Div([
        html.Div("CLUSTERING", style={"fontSize": "11px", "fontWeight": 700,
                                      "color": theme.MUTED, "letterSpacing": ".08em",
                                      "marginBottom": "8px"}),
        html.Div([
            html.Span("Algorithm", style={"fontWeight": 600, "fontSize": "13px"}),
            dcc.Dropdown(id=ids.ALGORITHM, options=cc.ALGORITHM_NAMES,
                         value="KMeans", clearable=False,
                         style={"marginTop": "4px", "marginBottom": "12px"}),
        ]),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "10px"},
                 children=[
            html.Div([
                html.Span("Cluster count k", style={"fontWeight": 600, "fontSize": "12px"}),
                dcc.Input(id=ids.N_CLUSTERS, type="number", min=2, max=12, step=1, value=3,
                          style={"width": "100%", "marginTop": "4px", "padding": "6px", 
                                 "borderRadius": "6px", "border": f"1px solid {theme.LINE}"}),
                html.Div("KMeans / Spectral / Agglo / GMM",
                         style={"fontSize": "10px", "color": theme.MUTED, "marginTop": "2px"}),
            ]),
            html.Div([
                html.Span("Min cluster size", style={"fontWeight": 600, "fontSize": "12px"}),
                dcc.Input(id=ids.MIN_CLUSTER_SIZE, type="number", min=2, max=100, step=1,
                          value=cc.MIN_CLUSTER_SIZE,
                          style={"width": "100%", "marginTop": "4px", "padding": "6px",
                                 "borderRadius": "6px", "border": f"1px solid {theme.LINE}"}),
                html.Div("OPTICS / HDBSCAN",
                         style={"fontSize": "10px", "color": theme.MUTED, "marginTop": "2px"}),
            ]),
        ]),
    ])


def register_callbacks(app):
    @app.callback(
        Output(ids.N_CLUSTERS, "value"), 
        Input(ids.FAMILY, "value"))
    def sync_k(family):
        """Reset k to the family's natural cluster count when the dataset changes."""
        return cc.DATASET_FAMILIES[family]["n_clusters"]

    @app.callback(
        Output(ids.N_CLUSTERS, "disabled"),
        Output(ids.MIN_CLUSTER_SIZE, "disabled"),
        Input(ids.ALGORITHM, "value"),
    )
    def toggle_cluster_inputs(algorithm):
        """Enable only the field the chosen algorithm actually uses."""
        uses_k = algorithm in K_BASED_ALGORITHMS
        return not uses_k, uses_k
