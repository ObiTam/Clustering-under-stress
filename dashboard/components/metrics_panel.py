"""Metric tables: internal, external, and all-algorithms comparison.

The tables always score the actual prediction, so they ignore the scatter's
true/predicted colouring toggle.
"""

import numpy as np
from dash import dcc, html, Input, Output, State, ALL

import data_cache
import docs
import helper as cc
import ids
import theme
from components import help_panel


def _cell(text, **style):
    base = {"padding": "7px 10px", "borderBottom": f"1px solid {theme.LINE}",
            "fontSize": "13px", "fontVariantNumeric": "tabular-nums"}
    base.update(style)
    return html.Td(text, style=base)


def _header(cols):
    return html.Tr([html.Th(c, style={"textAlign": "left" if i == 0 else "right",
                                       "padding": "6px 10px", "fontSize": "11px",
                                       "color": theme.MUTED, "textTransform": "uppercase",
                                       "letterSpacing": ".05em",
                                       "borderBottom": f"2px solid {theme.LINE}"})
                    for i, c in enumerate(cols)])


def _scroll_table(rows):
    """A full-width table that scrolls sideways when its card is too narrow."""
    return html.Div(className="table-scroll", children=html.Table(
        rows, style={"width": "100%", "borderCollapse": "collapse"}))


def _metric_tip(name):
    """Full hover text for a metric, or None if it has no docs entry."""
    meta = docs.METRICS.get(name)
    return None if meta is None else f'{meta["short"]} {meta["long"]} ({meta["range"]}.)'


def _metric_name(name, right=False):
    """A metric's name plus a hover icon carrying its definition and range."""
    tip = _metric_tip(name)
    if tip is None:
        return name
    return html.Div([html.Span(name), help_panel.info(tip)],
                    style={"display": "flex", "alignItems": "center",
                           "justifyContent": "flex-end" if right else "flex-start"})


def _num(value):
    """Pull the comparable scalar from a metric value (excl.-noise for tuples).

    That is the leading number in the cell — the quality of the clusters a
    method actually committed to, ignoring the points it discarded as noise.
    """
    return value[0] if isinstance(value, tuple) else value


def internal_table(X, y_true, y_pred, algo):
    """Internal metrics, scoring the ground-truth labelling beside the algorithm's."""
    gt = cc.internal_metrics(X, y_true)
    pr = cc.internal_metrics(X, y_pred)
    rows = [_header(["Metric", "", "Ground truth", algo])]
    for m in cc.INTERNAL_METRICS:
        arrow = "↑" if cc.METRIC_DIRECTION[m] == "higher" else "↓"
        rows.append(html.Tr([
            _cell(_metric_name(m), textAlign="left", fontWeight=600),
            _cell(arrow, textAlign="center", color=theme.MUTED, width="26px"),
            _cell(cc.format_metric_cell(gt[m]), textAlign="right", color=theme.MUTED),
            _cell(cc.format_metric_cell(pr[m]), textAlign="right", fontWeight=600),
        ]))
    return _scroll_table(rows)


def external_table(y_true, y_pred, algo):
    """ARI / NMI plus the true and predicted noise percentages."""
    ext = cc.external_metrics(y_true, y_pred)
    rows = [_header(["Metric", algo])]

    def score_row(name, key, val):
        # Green / amber / red banding, so a weak score reads at a glance.
        col = theme.INK
        if not np.isnan(val):
            col = theme.GOOD if val >= 0.75 else (theme.BAD if val < 0.4 else "#b45309")
        rows.append(html.Tr([
            _cell(_metric_name(key), textAlign="left", fontWeight=600),
            _cell(cc._fmt1(val), textAlign="right", fontWeight=700, color=col),
        ]))

    score_row("Adjusted Rand Index (ARI)", "ARI", ext["ARI"])
    score_row("Normalized Mutual Info (NMI)", "NMI", ext["NMI"])
    rows.append(html.Tr([
        _cell("True noise %", textAlign="left", color=theme.MUTED),
        _cell(f'{ext["True Noise %"]:.1f}%', textAlign="right", color=theme.MUTED),
    ]))
    rows.append(html.Tr([
        _cell("Predicted noise %", textAlign="left", color=theme.MUTED),
        _cell(f'{ext["Pred Noise %"]:.1f}%', textAlign="right", color=theme.MUTED),
    ]))
    return _scroll_table(rows)


def compare_table(family, params_key, k, mcs, y_true):
    """Every algorithm reclustered on the current dataset, best value per column."""
    metric_keys = ["Silhouette", "DBCV", "Dunn", "ARI", "NMI"]
    cols = [
        "Algorithm",
        html.Div(["k pred", help_panel.info(
            "How many clusters this algorithm actually produced, ignoring noise. "
            "For OPTICS and HDBSCAN this is discovered, not requested, so it can "
            "differ from k.")],
            style={"display": "flex", "alignItems": "center",
                   "justifyContent": "flex-end"}),
    ] + [_metric_name(mk, right=True)
         for mk in metric_keys]
    X, _ = data_cache.get_dataset(family, params_key)

    # Refit each algorithm; get_prediction is cached, so repeats are free.
    data = {}
    for algo in cc.ALGORITHM_NAMES:
        pred = data_cache.get_prediction(family, params_key, algo, k, mcs)
        res = cc.evaluate_clustering(X, y_true, pred)
        data[algo] = {"kpred": cc.n_predicted_clusters(pred), "res": res}

    # Best value per metric column (respecting direction; ignore NaN). Ties are
    # compared at the 3-dp precision the cells are displayed at, so every
    # algorithm showing the winning number is highlighted, not just the first.
    best = {}
    for mk in metric_keys:
        vals = [(round(_num(data[a]["res"][mk]), 3), a) for a in cc.ALGORITHM_NAMES
                if not np.isnan(_num(data[a]["res"][mk]))]
        if vals:
            top = (max if cc.METRIC_DIRECTION[mk] == "higher" else min)(v for v, _ in vals)
            best[mk] = {a for v, a in vals if v == top}

    rows = [_header(cols)]
    for algo in cc.ALGORITHM_NAMES:
        d = data[algo]
        meta = docs.ALGORITHMS.get(algo)
        name = algo if meta is None else html.Div(
            [html.Span(algo), help_panel.info(meta["short"])],
            style={"display": "flex", "alignItems": "center"})
        cells = [_cell(name, textAlign="left", fontWeight=600),
                 _cell(str(d["kpred"]), textAlign="right", color=theme.MUTED)]
        for mk in metric_keys:
            txt = cc.format_metric_cell(d["res"][mk])
            hi = algo in best.get(mk, ())
            cells.append(_cell(txt, textAlign="right",
                               fontWeight=700 if hi else 400,
                               color=theme.ACCENT if hi else theme.INK,
                               background="#eef0fe" if hi else None))
        rows.append(html.Tr(cells))
    return _scroll_table(rows)


def layout():
    """The three metric cards, for the main column."""
    return html.Div(style={"display": "flex", "flexDirection": "column", "gap": "18px"},
                    children=[
        # Dismissal is remembered in the browser's localStorage across reloads.
        dcc.Store(id=ids.WAIT_NOTE_DISMISSED, storage_type="local"),
        html.Div(id=ids.WAIT_NOTE,
                 style={"background": "#fff8e6", "border": "1px solid #f3d9a4",
                        "borderRadius": "10px", "padding": "9px 10px 9px 14px",
                        "fontSize": "12px", "color": "#7a4b00", "lineHeight": "1.5",
                        "display": "flex", "alignItems": "flex-start", "gap": "10px"},
                 children=[
            html.Div([
                html.Strong("Please wait for the numbers to update. "),
                "The metrics are calculated separately from the plot above and usually "
                "finish a few seconds after it. The bottom table refits all six "
                "algorithms, so it is the slowest (Spectral and OPTICS especially, at "
                "large sample sizes). A spinning dot means a table is still out of date.",
            ], style={"flex": "1"}),
            html.Button("×", id=ids.WAIT_NOTE_CLOSE, n_clicks=0, title="Dismiss",
                        **{"aria-label": "Dismiss notice"},
                        style={"flex": "none", "border": "none", "background": "none",
                               "color": "#7a4b00", "fontSize": "18px", "lineHeight": "1",
                               "cursor": "pointer", "padding": "0 4px"}),
        ]),
        html.Div(className="metrics-grid", children=[
            html.Div(style=theme.CARD, children=[
                help_panel.label_with_info("Internal metrics",
                                           docs.CONTROLS["internal_table"],
                                           size="14px", weight=700),
                html.Div("Cluster quality from geometry alone — no ground truth used. "
                         "Ground-truth column is the score the true labelling itself earns.",
                         style={"fontSize": "11px", "color": theme.MUTED, "margin": "2px 0 10px"}),
                dcc.Loading(html.Div(id=ids.INTERNAL_TABLE), type="dot", color=theme.ACCENT),
                html.Div(style={"display": "flex", "alignItems": "center",
                                "fontSize": "10.5px", "color": theme.MUTED,
                                "marginTop": "8px"}, children=[
                    html.Span("Shown as excl. noise (incl. noise) where a method "
                              "labels points as noise (−1)."),
                    help_panel.info(docs.CONTROLS["noise_note"]),
                ]),
            ]),
            html.Div(style=theme.CARD, children=[
                help_panel.label_with_info("External metrics",
                                           docs.CONTROLS["external_table"],
                                           size="14px", weight=700),
                html.Div("Agreement between predicted and true labels.",
                         style={"fontSize": "11px", "color": theme.MUTED, "margin": "2px 0 10px"}),
                dcc.Loading(html.Div(id=ids.EXTERNAL_TABLE), type="dot", color=theme.ACCENT),
            ]),
        ]),
        html.Div(style=theme.CARD, children=[
            help_panel.label_with_info("All algorithms on this dataset",
                                       docs.CONTROLS["compare_table"],
                                       size="14px", weight=700),
            html.Div("Every algorithm reclustered on the current data. "
                     "Best value in each column is highlighted.",
                     style={"fontSize": "11px", "color": theme.MUTED, "margin": "2px 0 10px"}),
            dcc.Loading(html.Div(id=ids.COMPARE_TABLE), type="dot", color=theme.ACCENT),
        ]),
    ])


def register_callbacks(app):
    # Clientside, so dismissing the notice never waits on the (busy) server.
    app.clientside_callback(
        "function(n) { return true; }",
        Output(ids.WAIT_NOTE_DISMISSED, "data"),
        Input(ids.WAIT_NOTE_CLOSE, "n_clicks"),
        prevent_initial_call=True,
    )
    app.clientside_callback(
        "function(dismissed) { return !!dismissed; }",
        Output(ids.WAIT_NOTE, "hidden"),
        Input(ids.WAIT_NOTE_DISMISSED, "data"),
    )

    @app.callback(
        Output(ids.INTERNAL_TABLE, "children"),
        Output(ids.EXTERNAL_TABLE, "children"),
        Output(ids.COMPARE_TABLE, "children"),
        Input(ids.FAMILY, "value"),
        Input({"type": ids.PARAM_TYPE, "key": ALL}, "value"),
        State({"type": ids.PARAM_TYPE, "key": ALL}, "id"),
        Input(ids.ALGORITHM, "value"),
        Input(ids.N_CLUSTERS, "value"),
        Input(ids.MIN_CLUSTER_SIZE, "value"),
    )
    def update_metrics(family, param_values, param_ids, algorithm, k, mcs):
        """Rescore all three tables against the current dataset and algorithm."""
        params = data_cache.params_from_slider_inputs(family, param_values, param_ids)
        k, mcs = data_cache.resolve_clustering_params(family, k, mcs)
        key = data_cache.params_key(params)

        X, y_true = data_cache.get_dataset(family, key)
        y_pred = data_cache.get_prediction(family, key, algorithm, k, mcs)

        internal = internal_table(X, y_true, y_pred, algorithm)
        external = external_table(y_true, y_pred, algorithm)
        compare = compare_table(family, key, k, mcs, y_true)
        return internal, external, compare
