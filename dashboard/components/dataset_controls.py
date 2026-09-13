"""Dataset picker: plot dimension, family, and that family's parameter sliders."""

from dash import dcc, html, Input, Output, State, ALL

import docs
import helper as cc
import ids
import theme
from components import help_panel

DEFAULT_DIM = 2
DEFAULT_FAMILY = "gaussian"


def _family_options(dim):
    """Dropdown options restricted to families of the given dimension."""
    return [{"label": cc.DATASET_FAMILIES[key]["label"], "value": key}
            for key in cc.families_by_dim(dim)]


def _slider_tip(spec):
    """Hover text for a slider: what it does, plus its range and default."""
    return (f'{spec["help"]}. \n'
            f'Range {spec["min"]:g} to {spec["max"]:g}, '
            f'default {spec["default"]:g}\n. Every plot and metric below recomputes '
            f'as you drag.')


def _slider_row(spec):
    """One labelled slider built from a DATASET_FAMILIES param spec."""
    # Five evenly spaced tick marks across the slider's range.
    marks_step = (spec["max"] - spec["min"]) / 4
    marks, value = {}, spec["min"]
    while value <= spec["max"] + 1e-9:
        marks[round(value, 3)] = {"label": f"{value:g}",
                                   "style": {"fontSize": "10px", "color": theme.MUTED}}
        value += marks_step
    return html.Div([
        html.Div(
            style={"marginBottom": "6px", "display": "flex", "alignItems": "center",
                   "justifyContent": "space-between"},
            children=[
            # Heading and its icon travel together; the value sits on the right.
            html.Span([spec["label"], help_panel.info(_slider_tip(spec))],
                      style={"display": "inline-flex", "alignItems": "center",
                             "fontWeight": 600, "fontSize": "13px"}),
            html.Span(id={"type": ids.PARAM_VAL_TYPE, "key": spec["key"]},
                      style={"fontVariantNumeric": "tabular-nums",
                             "color": theme.ACCENT, "fontWeight": 600, "fontSize": "13px"}),
        ]),
        dcc.Slider(
            id={"type": ids.PARAM_TYPE, "key": spec["key"]},
            min=spec["min"], max=spec["max"], step=spec["step"],
            value=spec["default"], marks=marks, updatemode="mouseup",
            tooltip={"placement": "bottom", "always_visible": False},
        ),
        html.Div(spec["help"], style={"fontSize": "11px", "color": theme.MUTED,
                                      "marginTop": "6px", "marginBottom": "6px"}),
    ], style={"marginBottom": "14px"})


def layout():
    return html.Div([
        help_panel.section_label("PLOT DIMENSION", docs.CONTROLS["dim_mode"]),
        dcc.RadioItems(
            id=ids.DIM_MODE,
            options=[{"label": " 2D", "value": 2}, {"label": " 3D", "value": 3}],
            value=DEFAULT_DIM, inline=True,
            labelStyle={"marginRight": "16px", "fontSize": "13px", "cursor": "pointer"},
            style={"marginTop": "6px", "marginBottom": "12px"},
        ),

        help_panel.section_label("DATASET", docs.CONTROLS["family"]),
        dcc.Dropdown(id=ids.FAMILY, options=_family_options(DEFAULT_DIM),
                     value=DEFAULT_FAMILY, clearable=False,
                     style={"marginTop": "6px", "marginBottom": "4px"}),
        html.Div(id=ids.FAMILY_DESC, style={"fontSize": "11px", "color": theme.MUTED,
                                            "marginBottom": "14px"}),

        help_panel.section_label("SHAPE PARAMETERS", docs.CONTROLS["params"]),
        html.Div(id=ids.PARAM_CONTAINER, style={"marginTop": "10px"}),
    ])


def register_callbacks(app):
    @app.callback(
        Output(ids.PARAM_CONTAINER, "children"),
        Output(ids.FAMILY_DESC, "children"),
        Input(ids.FAMILY, "value"),
    )
    def render_params(family):
        """Redraw the slider set for whichever family is picked."""
        fam = cc.DATASET_FAMILIES[family]
        sliders = [_slider_row(spec) for spec in fam["params"]]
        desc = f"{fam['dim']}D · natural cluster count = {fam['n_clusters']}"
        return sliders, desc

    @app.callback(
        Output(ids.FAMILY, "options"),
        Output(ids.FAMILY, "value"),
        Input(ids.DIM_MODE, "value"),
        State(ids.FAMILY, "value"),
    )
    def switch_dimension(dim, current_family):
        """Restrict the family dropdown to 2D or 3D families."""
        options = _family_options(dim)
        keys = [o["value"] for o in options]
        # Keep the current family if it already matches the chosen dimension.
        value = current_family if current_family in keys else keys[0]
        return options, value

    @app.callback(
        Output({"type": ids.PARAM_VAL_TYPE, "key": ALL}, "children"),
        Input({"type": ids.PARAM_TYPE, "key": ALL}, "value"),
    )
    def echo_values(values):
        """Print each slider's live value next to its label."""
        out = []
        for v in values:
            if v is None:
                out.append("")
            elif float(v).is_integer():
                out.append(f"{int(v)}")
            else:
                out.append(f"{v:g}")
        return out
