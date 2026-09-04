"""
Clustering Metrics Under Stress — Interactive Dashboard
=======================================================

A Dash app for clustering experiments live:

  * pick a 2D dataset family (Gaussian Blobs, Moons, Lines, Rings)
  * reshape it with family-specific sliders (separation, spread, noise, ...)
  * pick a clustering algorithm and its cluster count / min-cluster-size
  * toggle the scatter between TRUE labels and PREDICTED labels
  * see every internal + external metric recomputed on each change, with the
    ground-truth internal scores shown alongside the algorithm's, so the
    internal/external divergence is visible at a glance
  * an all-algorithms comparison table for the current dataset

Run:  python app.py   then open http://127.0.0.1:8050
"""

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, ALL

import helper as cc

# --------------------------------------------------------------------------- #
# Palette / style
# --------------------------------------------------------------------------- #
INK = "#1a1c2c"
PANEL = "#ffffff"
BG = "#f4f5f9"
MUTED = "#6b7280"
LINE = "#e5e7eb"
ACCENT = "#4f46e5"
GOOD = "#0f9d58"
BAD = "#d93025"
NOISE_COL = "#c3c7d1"

# Qualitative colours for cluster labels (colour-blind friendly-ish).
CLUSTER_COLORS = ["#4f46e5", "#e8710a", "#0f9d58", "#d93025", "#9333ea",
                  "#00838f", "#c2185b", "#5d4037", "#455a64", "#7cb342"]

FONT = "'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"


# --------------------------------------------------------------------------- #
# Cached compute (keys are primitive tuples so lru_cache works)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=256)
def _cached_dataset(family, params_items):
    params = dict(params_items)
    X, y = cc.generate_dataset(family, params)
    return X, y


@lru_cache(maxsize=1024)
def _cached_prediction(family, params_items, algo, k, mcs):
    X, _ = _cached_dataset(family, params_items)
    return cc.run_algorithm(X, algo, n_clusters=k, min_samples=mcs)


def _params_items(params):
    """Hashable, order-stable representation of the params dict."""
    return tuple(sorted((k, float(v)) for k, v in params.items()))


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
app = Dash(__name__, title="Clustering Metrics Under Stress")
server = app.server  # for gunicorn / deployment

CARD = {"background": PANEL, "border": f"1px solid {LINE}", "borderRadius": "12px",
        "padding": "18px 20px", "boxShadow": "0 1px 2px rgba(16,24,40,.04)"}


def slider_row(spec):
    is_int = spec["step"] >= 1 and float(spec["step"]).is_integer() and \
        spec["key"] in ("n_samples", "n_noise", "seed")
    marks_step = (spec["max"] - spec["min"]) / 4
    marks = {}
    v = spec["min"]
    while v <= spec["max"] + 1e-9:
        marks[round(v, 3)] = {"label": f"{v:g}", "style": {"fontSize": "10px", "color": MUTED}}
        v += marks_step
    return html.Div([
        html.Div([
            html.Span(spec["label"], style={"fontWeight": 600, "fontSize": "13px"}),
            html.Span(id={"type": "param-val", "key": spec["key"]},
                      style={"float": "right", "fontVariantNumeric": "tabular-nums",
                             "color": ACCENT, "fontWeight": 600, "fontSize": "13px"}),
        ]),
        dcc.Slider(
            id={"type": "param", "key": spec["key"]},
            min=spec["min"], max=spec["max"], step=spec["step"],
            value=spec["default"], marks=marks, updatemode="mouseup",
            tooltip={"placement": "bottom", "always_visible": False},
        ),
        html.Div(spec["help"], style={"fontSize": "11px", "color": MUTED,
                                      "marginTop": "6px", "marginBottom": "6px"}),
    ], style={"marginBottom": "14px"})


def family_options(dim=2):
    """Dataset dropdown options restricted to families of the given dimension."""
    return [{"label": cc.DATASET_FAMILIES[k]["label"], "value": k}
            for k in cc.families_by_dim(dim)]


DEFAULT_DIM = 2
DEFAULT_FAMILY = "gaussian"

# Point-cloud colouring for a cluster id.
def cluster_color(lbl):
    return NOISE_COL if int(lbl) == -1 else CLUSTER_COLORS[int(lbl) % len(CLUSTER_COLORS)]

app.layout = html.Div(style={
    "fontFamily": FONT, "background": BG, "minHeight": "100vh",
    "color": INK, "padding": "22px 26px",
}, children=[
    # Header
    html.Div([
        html.H1("Clustering Metrics Under Stress",
                style={"margin": "0", "fontSize": "24px", "letterSpacing": "-.3px"}),
        html.Div("Interactive metric evaluation dashboard · reshape a dataset, "
                 "recluster it, and watch the internal and external scores move.",
                 style={"color": MUTED, "fontSize": "13px", "marginTop": "4px"}),
    ], style={"marginBottom": "18px"}),

    html.Div(style={"display": "grid", "gridTemplateColumns": "340px 1fr",
                    "gap": "18px", "alignItems": "start"}, children=[

        # ---------------- Left: controls ----------------
        html.Div(style={**CARD, "position": "sticky", "top": "16px"}, children=[
            # Dimension switch
            html.Div("PLOT DIMENSION", style={"fontSize": "11px", "fontWeight": 700,
                                              "color": MUTED, "letterSpacing": ".08em"}),
            dcc.RadioItems(
                id="dim-mode",
                options=[{"label": " 2D", "value": 2}, {"label": " 3D", "value": 3}],
                value=DEFAULT_DIM, inline=True,
                labelStyle={"marginRight": "16px", "fontSize": "13px",
                            "cursor": "pointer"},
                style={"marginTop": "6px", "marginBottom": "12px"},
            ),

            # Dataset controls
            html.Div("DATASET", style={"fontSize": "11px", "fontWeight": 700,
                                       "color": MUTED, "letterSpacing": ".08em"}),
            dcc.Dropdown(id="family", options=family_options(DEFAULT_DIM),
                         value=DEFAULT_FAMILY,
                         clearable=False, style={"marginTop": "6px", "marginBottom": "4px"}),
            html.Div(id="family-desc", style={"fontSize": "11px", "color": MUTED,
                                              "marginBottom": "14px"}),

            html.Div(id="param-container"),

            html.Hr(style={"border": "none", "borderTop": f"1px solid {LINE}",
                           "margin": "12px 0"}),

            # Clustering controls
            html.Div("CLUSTERING", style={"fontSize": "11px", "fontWeight": 700,
                                          "color": MUTED, "letterSpacing": ".08em",
                                          "marginBottom": "8px"}),
            html.Div([
                html.Span("Algorithm", style={"fontWeight": 600, "fontSize": "13px"}),
                dcc.Dropdown(id="algorithm", options=cc.ALGORITHM_NAMES,
                             value="KMeans", clearable=False,
                             style={"marginTop": "4px", "marginBottom": "12px"}),
            ]),
            html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr",
                            "gap": "10px"}, children=[
                html.Div([
                    html.Span("Cluster count k", style={"fontWeight": 600, "fontSize": "12px"}),
                    dcc.Input(id="n-clusters", type="number", min=2, max=12, step=1,
                              value=3, style={"width": "100%", "marginTop": "4px",
                                              "padding": "6px", "borderRadius": "6px",
                                              "border": f"1px solid {LINE}"}),
                    html.Div("KMeans / Spectral / Agglo / GMM",
                             style={"fontSize": "10px", "color": MUTED, "marginTop": "2px"}),
                ]),
                html.Div([
                    html.Span("Min cluster size", style={"fontWeight": 600, "fontSize": "12px"}),
                    dcc.Input(id="min-cluster-size", type="number", min=2, max=100, step=1,
                              value=cc.MIN_CLUSTER_SIZE,
                              style={"width": "100%", "marginTop": "4px",
                                     "padding": "6px", "borderRadius": "6px",
                                     "border": f"1px solid {LINE}"}),
                    html.Div("OPTICS / HDBSCAN",
                             style={"fontSize": "10px", "color": MUTED, "marginTop": "2px"}),
                ]),
            ]),

            html.Hr(style={"border": "none", "borderTop": f"1px solid {LINE}",
                           "margin": "14px 0 12px"}),

            html.Div("SCATTER COLOURING", style={"fontSize": "11px", "fontWeight": 700,
                                                 "color": MUTED, "letterSpacing": ".08em",
                                                 "marginBottom": "6px"}),
            dcc.RadioItems(
                id="view-mode",
                options=[{"label": " True labels", "value": "true"},
                         {"label": " Predicted labels", "value": "pred"}],
                value="true", labelStyle={"display": "block", "fontSize": "13px",
                                          "margin": "3px 0", "cursor": "pointer"},
            ),
        ]),

        # ---------------- Right: plot + metrics ----------------
        html.Div(style={"display": "flex", "flexDirection": "column", "gap": "18px"},
                 children=[
            html.Div(style=CARD, children=[
                html.Div(id="scatter-caption",
                         style={"fontSize": "13px", "fontWeight": 600, "marginBottom": "2px"}),
                dcc.Loading(dcc.Graph(id="scatter", config={"displModeBar": False},
                                      style={"height": "460px"}), type="dot", color=ACCENT),
            ]),

            html.Div(style={"display": "grid", "gridTemplateColumns": "1.35fr 1fr",
                            "gap": "18px"}, children=[
                html.Div(style=CARD, children=[
                    html.Div("Internal metrics", style={"fontWeight": 700, "fontSize": "14px"}),
                    html.Div("Cluster quality from geometry alone — no ground truth used. "
                             "Ground-truth column is the score the true labelling itself earns.",
                             style={"fontSize": "11px", "color": MUTED, "margin": "2px 0 10px"}),
                    html.Div(id="internal-table"),
                    html.Div("Shown as excl. noise (incl. noise) where a method labels "
                             "points as noise (−1).",
                             style={"fontSize": "10.5px", "color": MUTED, "marginTop": "8px"}),
                ]),
                html.Div(style=CARD, children=[
                    html.Div("External metrics", style={"fontWeight": 700, "fontSize": "14px"}),
                    html.Div("Agreement between predicted and true labels.",
                             style={"fontSize": "11px", "color": MUTED, "margin": "2px 0 10px"}),
                    html.Div(id="external-table"),
                ]),
            ]),

            html.Div(style=CARD, children=[
                html.Div("All algorithms on this dataset",
                         style={"fontWeight": 700, "fontSize": "14px"}),
                html.Div("Every algorithm reclustered on the current data. "
                         "Best value in each column is highlighted.",
                         style={"fontSize": "11px", "color": MUTED, "margin": "2px 0 10px"}),
                dcc.Loading(html.Div(id="compare-table"), type="dot", color=ACCENT),
            ]),
        ]),
    ]),

    html.Div("Built on the COMP702 clustering pipeline · KMeans · Spectral · OPTICS · "
             "HDBSCAN · Agglomerative · GMM",
             style={"textAlign": "center", "color": MUTED, "fontSize": "11px",
                    "marginTop": "22px"}),
])


# --------------------------------------------------------------------------- #
# Callback: render family-specific sliders + reset k / description
# --------------------------------------------------------------------------- #
@app.callback(
    Output("param-container", "children"), # parameters for the selected dataset family
    Output("family-desc", "children"), # description of the selected family
    Input("family", "value"), # dataset family selected
)
def render_params(family):
    fam = cc.DATASET_FAMILIES[family]
    sliders = [slider_row(spec) for spec in fam["params"]]
    desc = f"{fam['dim']}D · natural cluster count = {fam['n_clusters']}"
    return sliders, desc


@app.callback(
    Output("n-clusters", "value"),
    Input("family", "value"),
)
def sync_k(family):
    """Reset k to the family's natural cluster count when the dataset changes."""
    return cc.DATASET_FAMILIES[family]["n_clusters"]


# Echo each slider's live value next to its label.
@app.callback(
    Output({"type": "param-val", "key": ALL}, "children"),
    Input({"type": "param", "key": ALL}, "value"),
)
def echo_values(values):
    out = []
    for v in values:
        if v is None:
            out.append("")
        elif float(v).is_integer():
            out.append(f"{int(v)}")
        else:
            out.append(f"{v:g}")
    return out


# --------------------------------------------------------------------------- #
# Helpers to build HTML metric tables
# --------------------------------------------------------------------------- #
def _cell(text, **style):
    base = {"padding": "7px 10px", "borderBottom": f"1px solid {LINE}",
            "fontSize": "13px", "fontVariantNumeric": "tabular-nums"}
    base.update(style)
    return html.Td(text, style=base)


def _header(cols):
    return html.Tr([html.Th(c, style={"textAlign": "left" if i == 0 else "right",
                                       "padding": "6px 10px", "fontSize": "11px",
                                       "color": MUTED, "textTransform": "uppercase",
                                       "letterSpacing": ".05em",
                                       "borderBottom": f"2px solid {LINE}"})
                    for i, c in enumerate(cols)])


def internal_table(X, y_true, y_pred, algo):
    gt = cc.internal_metrics(X, y_true)
    pr = cc.internal_metrics(X, y_pred)
    rows = [_header(["Metric", "", "Ground truth", algo])]
    for m in cc.INTERNAL_METRICS:
        arrow = "↑" if cc.METRIC_DIRECTION[m] == "higher" else "↓"
        rows.append(html.Tr([
            _cell(m, textAlign="left", fontWeight=600),
            _cell(arrow, textAlign="center", color=MUTED, width="26px"),
            _cell(cc.format_metric_cell(gt[m]), textAlign="right", color=MUTED),
            _cell(cc.format_metric_cell(pr[m]), textAlign="right", fontWeight=600),
        ]))
    return html.Table(rows, style={"width": "100%", "borderCollapse": "collapse"})


def external_table(y_true, y_pred, algo):
    ext = cc.external_metrics(y_true, y_pred)
    rows = [_header(["Metric", algo])]

    def score_row(name, val, colorize=True):
        col = INK
        if colorize and not np.isnan(val):
            col = GOOD if val >= 0.75 else (BAD if val < 0.4 else "#b45309")
        rows.append(html.Tr([
            _cell(name, textAlign="left", fontWeight=600),
            _cell(cc._fmt1(val), textAlign="right", fontWeight=700, color=col),
        ]))

    score_row("Adjusted Rand Index (ARI)", ext["ARI"])
    score_row("Normalized Mutual Info (NMI)", ext["NMI"])
    rows.append(html.Tr([
        _cell("True noise %", textAlign="left", color=MUTED),
        _cell(f'{ext["True Noise %"]:.1f}%', textAlign="right", color=MUTED),
    ]))
    rows.append(html.Tr([
        _cell("Predicted noise %", textAlign="left", color=MUTED),
        _cell(f'{ext["Pred Noise %"]:.1f}%', textAlign="right", color=MUTED),
    ]))
    return html.Table(rows, style={"width": "100%", "borderCollapse": "collapse"})


def _num(value):
    """Pull the comparable scalar from a metric value (with-noise for tuples)."""
    if isinstance(value, tuple):
        return value[1]
    return value


def compare_table(family, params_items, k, mcs, y_true):
    cols = ["Algorithm", "k pred", "Silhouette", "DBCV", "Dunn", "ARI", "NMI"]
    metric_keys = ["Silhouette", "DBCV", "Dunn", "ARI", "NMI"]
    X, _ = _cached_dataset(family, params_items)

    data = {}
    for algo in cc.ALGORITHM_NAMES:
        pred = _cached_prediction(family, params_items, algo, k, mcs)
        res = cc.evaluate_clustering(X, y_true, pred)
        data[algo] = {"kpred": cc.n_predicted_clusters(pred), "res": res, "pred": pred}

    # Best value per metric column (respecting direction; ignore NaN).
    best = {}
    for mk in metric_keys:
        vals = [(_num(data[a]["res"][mk]), a) for a in cc.ALGORITHM_NAMES
                if not np.isnan(_num(data[a]["res"][mk]))]
        if vals:
            if cc.METRIC_DIRECTION[mk] == "higher":
                best[mk] = max(vals)[1]
            else:
                best[mk] = min(vals)[1]

    rows = [_header(cols)]
    for algo in cc.ALGORITHM_NAMES:
        d = data[algo]
        cells = [_cell(algo, textAlign="left", fontWeight=600),
                 _cell(str(d["kpred"]), textAlign="right", color=MUTED)]
        for mk in metric_keys:
            val = d["res"][mk]
            txt = cc.format_metric_cell(val)
            hi = best.get(mk) == algo
            cells.append(_cell(txt, textAlign="right",
                               fontWeight=700 if hi else 400,
                               color=ACCENT if hi else INK,
                               background="#eef0fe" if hi else None))
        rows.append(html.Tr(cells))
    return html.Table(rows, style={"width": "100%", "borderCollapse": "collapse"})


# --------------------------------------------------------------------------- #
# Scatter
# --------------------------------------------------------------------------- #
def scatter_figure(X, labels, title, dim=2):
    """2D scatter, or a rotatable 3D scatter when dim == 3."""
    fig = go.Figure()
    is_3d = int(dim) == 3 and X.shape[1] >= 3

    for lbl in np.unique(labels):
        mask = labels == lbl
        noise = int(lbl) == -1
        name = "noise (\u22121)" if noise else f"cluster {int(lbl)}"
        col = cluster_color(lbl)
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
                            line=dict(width=0) if noise
                            else dict(width=0.5, color="white")),
                hoverinfo="skip" if noise else "all"))

    common = dict(
        margin=dict(l=10, r=10, t=6, b=10),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11)),
        font=dict(family=FONT, color=INK, size=12),
    )
    if is_3d:
        axis = dict(showgrid=True, gridcolor="#e8eaf0", zeroline=False,
                    showbackground=True, backgroundcolor="#fbfbfd",
                    title="")
        fig.update_layout(
            scene=dict(xaxis=axis, yaxis=dict(axis), zaxis=dict(axis),
                       # 'data' keeps the true proportions of the geometry
                       aspectmode="data",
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


# Algorithms that take a cluster count k vs. those that take a min cluster size.
K_BASED_ALGORITHMS = {"KMeans", "Spectral", "Agglomerative", "GMM"}


# Enable/disable the k / min-cluster-size inputs depending on which parameter
# the selected algorithm actually uses.
@app.callback(
    Output("n-clusters", "disabled"),
    Output("min-cluster-size", "disabled"),
    Input("algorithm", "value"),
)
def toggle_cluster_inputs(algorithm):
    uses_k = algorithm in K_BASED_ALGORITHMS
    return not uses_k, uses_k


# --------------------------------------------------------------------------- #
# Dimension switch: restrict the dataset dropdown to families of that dimension
# --------------------------------------------------------------------------- #
@app.callback(
    Output("family", "options"),
    Output("family", "value"),
    Input("dim-mode", "value"),
    State("family", "value"),
)
def switch_dimension(dim, current):
    opts = family_options(dim)
    keys = [o["value"] for o in opts]
    # Keep the current family if it already matches the chosen dimension.
    value = current if current in keys else keys[0]
    return opts, value


def _params_from_inputs(family, param_values, param_ids):
    """Slider values for the mounted sliders, falling back to spec defaults.

    Guards the transition frame when the family changed but the sliders for the
    new family have not been rendered yet.
    """
    fam = cc.DATASET_FAMILIES[family]
    params = {spec["key"]: spec["default"] for spec in fam["params"]}
    valid = set(params)
    for pid, val in zip(param_ids or [], param_values or []):
        if val is not None and pid["key"] in valid:
            params[pid["key"]] = val
    return params


# --------------------------------------------------------------------------- #
# Main callback
# --------------------------------------------------------------------------- #
@app.callback(
    Output("scatter", "figure"),
    Output("scatter-caption", "children"),
    Output("internal-table", "children"),
    Output("external-table", "children"),
    Output("compare-table", "children"),
    Input("family", "value"),
    Input({"type": "param", "key": ALL}, "value"),
    State({"type": "param", "key": ALL}, "id"),
    Input("algorithm", "value"),
    Input("n-clusters", "value"),
    Input("min-cluster-size", "value"),
    Input("view-mode", "value"),
)
def update(family, param_values, param_ids, algorithm, k, mcs, view_mode):
    fam = cc.DATASET_FAMILIES[family]
    dim = fam["dim"]

    params = _params_from_inputs(family, param_values, param_ids)
    k = int(k) if k else fam["n_clusters"]
    mcs = int(mcs) if mcs else cc.MIN_CLUSTER_SIZE
    items = _params_items(params)

    X, y_true = _cached_dataset(family, items)
    y_pred = _cached_prediction(family, items, algorithm, k, mcs)

    if view_mode == "true":
        fig = scatter_figure(X, y_true, "True labels", dim=dim)
        caption = f"{fam['label']} — coloured by TRUE labels · {len(X)} points"
    else:
        fig = scatter_figure(X, y_pred, "Predicted labels", dim=dim)
        caption = (f"{fam['label']} — coloured by {algorithm} PREDICTIONS · "
                   f"{cc.n_predicted_clusters(y_pred)} clusters found")

    internal = internal_table(X, y_true, y_pred, algorithm)
    external = external_table(y_true, y_pred, algorithm)
    compare = compare_table(family, items, k, mcs, y_true)

    return fig, caption, internal, external, compare


if __name__ == "__main__":
    app.run(debug=False, port=8050)