"""Page layout: header, sidebar + main content grid, footer.

Arranges markup pulled from the component modules; callbacks live with them.
"""

from dash import html

import theme
from components import clustering_controls, dataset_controls, metrics_panel, scatter_panel


def build():
    return html.Div(style={
        "fontFamily": theme.FONT, "background": theme.BG, "minHeight": "100vh",
        "color": theme.INK, "padding": "22px 26px",
    }, children=[
        _header(),
        html.Div(style={"display": "grid", "gridTemplateColumns": "340px 1fr",
                        "gap": "18px", "alignItems": "start"}, children=[
            _sidebar(),
            _main_column(),
        ]),
        _footer(),
    ])


def _header():
    return html.Div([
        html.H1("Clustering Metrics Under Stress", style={"margin": "0", "fontSize": "24px", "letterSpacing": "-.3px"}),
        html.Div("Interactive metric evaluation dashboard · reshape a dataset, recluster it, and watch the internal and external scores move.",
                 style={"color": theme.MUTED, "fontSize": "13px", "marginTop": "4px"}),
    ], style={"marginBottom": "18px"})


def _sidebar():
    return html.Div(style={**theme.CARD, "position": "sticky", "top": "16px"}, children=[
        dataset_controls.layout(),
        html.Hr(style={"border": "none", "borderTop": f"1px solid {theme.LINE}", "margin": "12px 0"}),
        clustering_controls.layout(),
        scatter_panel.sidebar_controls(),
    ])


def _main_column():
    return html.Div(style={"display": "flex", "flexDirection": "column", "gap": "18px"},
                    children=[
        scatter_panel.graph_card(),
        metrics_panel.layout(),
    ])


def _footer():
    return html.Div("Built on the COMP702 clustering pipeline · KMeans · Spectral · OPTICS · HDBSCAN · Agglomerative · GMM",
                     style={"textAlign": "center", "color": theme.MUTED, "fontSize": "11px",
                            "marginTop": "22px"})
