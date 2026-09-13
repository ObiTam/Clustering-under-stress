"""Hover tooltips and the full-page Help overlay.

`info()` is the little "?" icon used all over the sidebar and the metric cards;
`overlay()` is the Help sheet the header button opens. Both read their copy
from docs.py, so wording changes never touch layout code.
"""

from dash import ctx, html, Input, Output

import docs
import helper as cc
import ids
import theme


# --------------------------------------------------------------------------- #
# Hover icon
# --------------------------------------------------------------------------- #
def info(text):
    """A "?" icon that reveals `text` on hover or keyboard focus.

    The bubble is placed against the viewport by assets/tooltips.js, so it
    stays on-screen wherever the icon sits - no per-call alignment needed.
    """
    return html.Span(
        className="tip",
        tabIndex="0",
        # Native title as a fallback for anyone with CSS disabled.
        title=text,
        children=["?", html.Span(text, className="tip-body")],
    )


def label_with_info(text, tip, size="13px", weight=600):
    """A control label followed by its hover icon, on one baseline."""
    return html.Div(
        style={"display": "flex", "alignItems": "center", "fontWeight": weight,
               "fontSize": size},
        children=[html.Span(text), info(tip)],
    )


def section_label(text, tip):
    """An uppercase sidebar section heading with a hover icon."""
    return html.Div(
        style={"display": "flex", "alignItems": "center", "fontSize": "11px",
               "fontWeight": 700, "color": theme.MUTED, "letterSpacing": ".08em"},
        children=[html.Span(text), info(tip)],
    )


# --------------------------------------------------------------------------- #
# Help overlay
# --------------------------------------------------------------------------- #
def header_button():
    """The Help button that lives in the page header."""
    return html.Button("Guide Book", id=ids.HELP_OPEN, n_clicks=0,
                       className="help-btn")


def _links(pairs):
    """A muted line of reference links."""
    out = []
    for i, (label, url) in enumerate(pairs):
        if i:
            out.append(html.Span(" · ", style={"color": theme.LINE}))
        out.append(html.A(label, href=url, target="_blank", rel="noopener noreferrer"))
    return html.Div(out, style={"fontSize": "11.5px", "marginTop": "4px"})


def _entry(name, meta, badge=None):
    """One algorithm or metric block: name, badge, prose, reference links."""
    heading = [html.Span(name, style={"fontWeight": 700, "fontSize": "13.5px"})]
    if badge:
        heading.append(html.Span(badge, style={
            "marginLeft": "8px", "fontSize": "10.5px", "color": theme.ACCENT,
            "background": "#eef0fe", "padding": "2px 7px", "borderRadius": "10px",
            "fontWeight": 600, "verticalAlign": "middle"}))
    return html.Div(style={"padding": "11px 0", "borderBottom": f"1px solid {theme.LINE}"},
                    children=[
        html.Div(heading),
        html.P(f'{meta["short"]} {meta["long"]}',
               style={"fontSize": "12.5px", "lineHeight": "1.55",
                      "margin": "4px 0 0", "color": theme.INK}),
        _links(meta["links"]),
    ])


def _numbered_steps(steps):
    rows = []
    for i, (title, body) in enumerate(steps, start=1):
        rows.append(html.Div(style={"display": "flex", "gap": "11px",
                                    "margin": "0 0 11px"}, children=[
            html.Div(str(i), style={
                "flex": "none", "width": "21px", "height": "21px", "borderRadius": "50%",
                "background": theme.ACCENT, "color": "#fff", "fontSize": "11.5px",
                "fontWeight": 700, "display": "flex", "alignItems": "center",
                "justifyContent": "center", "marginTop": "1px"}),
            html.Div([
                html.Div(title, style={"fontWeight": 600, "fontSize": "13px"}),
                html.Div(body, style={"fontSize": "12.5px", "lineHeight": "1.55",
                                      "color": theme.MUTED}),
            ]),
        ]))
    return html.Div(rows)


def _bullets(items):
    return html.Ul([html.Li(t, style={"fontSize": "12.5px", "lineHeight": "1.55",
                                      "margin": "0 0 7px"}) for t in items],
                   style={"paddingLeft": "18px", "margin": "0"})


def _glossary():
    rows = []
    for term, meaning in docs.GLOSSARY:
        rows.append(html.Tr([
            html.Td(term, style={"padding": "5px 12px 5px 0", "fontWeight": 600,
                                 "fontSize": "12.5px", "whiteSpace": "nowrap",
                                 "verticalAlign": "top"}),
            html.Td(meaning, style={"padding": "5px 0", "fontSize": "12.5px",
                                    "lineHeight": "1.5", "color": theme.MUTED}),
        ]))
    return html.Table(rows, style={"borderCollapse": "collapse", "width": "100%"})


def _sheet():
    """The Help content itself."""
    internal = [m for m in cc.INTERNAL_METRICS if m in docs.METRICS]
    external = [m for m in cc.EXTERNAL_METRICS if m in docs.METRICS]
    return html.Div(className="help-sheet", children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between",
                        "alignItems": "flex-start", "gap": "16px"}, children=[
            html.Div([
                html.Div("Guide Book", style={"fontSize": "22px", "fontWeight": 700,
                                                "letterSpacing": "-.3px"}),
                html.Div("Everything on this page, explained.",
                         style={"color": theme.MUTED, "fontSize": "12.5px",
                                "marginTop": "2px"}),
            ]),
            html.Button("Close", id=ids.HELP_CLOSE, n_clicks=0, className="help-close"),
        ]),

        html.H2("What this dashboard is for"),
        html.P(docs.WHAT_IT_IS),

        html.H2("Getting started"),
        _numbered_steps(docs.QUICK_START),

        html.H2("The controls"),
        html.Div([
            _control_row("Plot dimension", docs.CONTROLS["dim_mode"]),
            _control_row("Dataset", docs.CONTROLS["family"]),
            _control_row("Dataset sliders", docs.CONTROLS["params"]),
            _control_row("Algorithm", docs.CONTROLS["algorithm"]),
            _control_row("Cluster count k", docs.CONTROLS["n_clusters"]),
            _control_row("Min cluster size", docs.CONTROLS["min_cluster_size"]),
            _control_row("Scatter colouring", docs.CONTROLS["view_mode"]),
        ]),

        html.H2("The algorithms"),
        html.Div([_entry(name, docs.ALGORITHMS[name],
                         badge=f'uses {docs.ALGORITHMS[name]["uses"]}')
                  for name in cc.ALGORITHM_NAMES if name in docs.ALGORITHMS]),

        html.H2("Internal metrics"),
        html.P("Computed from the data's geometry alone. These are the only scores "
               "you could compute on real, unlabelled data - which is why it matters "
               "so much whether they can be trusted."),
        html.Div([_entry(name, docs.METRICS[name], badge=docs.METRICS[name]["range"])
                  for name in internal]),

        html.H2("External metrics"),
        html.P("Computed by comparing the prediction against the known true labels. "
               "Treat these as the referee the internal metrics are being judged "
               "against."),
        html.Div([_entry(name, docs.METRICS[name], badge=docs.METRICS[name]["range"])
                  for name in external]),

        html.H2("Reading the noise column"),
        html.P(docs.CONTROLS["noise_note"]),

        html.H2("Things worth trying"),
        _bullets(docs.THINGS_TO_TRY),

        html.H2("Glossary"),
        _glossary(),

        html.Div(style={"marginTop": "22px", "paddingTop": "14px",
                        "borderTop": f"1px solid {theme.LINE}"}, children=[
            _links([("scikit-learn: clustering",
                     "https://scikit-learn.org/stable/modules/clustering.html"),
                    ("scikit-learn: clustering evaluation",
                     "https://scikit-learn.org/stable/modules/clustering.html"
                     "#clustering-performance-evaluation"),
                    ("Wikipedia: cluster analysis",
                     "https://en.wikipedia.org/wiki/Cluster_analysis")]),
        ]),
    ])


def _control_row(name, text):
    return html.Div(style={"display": "grid", "gridTemplateColumns": "150px 1fr",
                           "gap": "12px", "padding": "8px 0",
                           "borderBottom": f"1px solid {theme.LINE}"}, children=[
        html.Div(name, style={"fontWeight": 600, "fontSize": "12.5px"}),
        html.Div(text, style={"fontSize": "12.5px", "lineHeight": "1.55",
                              "color": theme.MUTED}),
    ])


def overlay():
    """The (initially hidden) Help sheet, mounted once at page level.

    The dismiss layer is a sibling of the sheet rather than its parent, so a
    click on the sheet itself can never be mistaken for a click outside it.
    """
    return html.Div(id=ids.HELP_OVERLAY, hidden=True, className="help-backdrop",
                    children=[
                        html.Div(id=ids.HELP_DISMISS, n_clicks=0,
                                 className="help-dismiss"),
                        _sheet(),
                    ])


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
def register_callbacks(app):
    @app.callback(
        Output(ids.HELP_OVERLAY, "hidden"),
        Input(ids.HELP_OPEN, "n_clicks"),
        Input(ids.HELP_CLOSE, "n_clicks"),
        Input(ids.HELP_DISMISS, "n_clicks"),
        prevent_initial_call=True,
    )
    def toggle_help(open_clicks, close_clicks, dismiss_clicks):
        """Open on the header button; close on Close or a click outside the sheet."""
        return ctx.triggered_id != ids.HELP_OPEN
