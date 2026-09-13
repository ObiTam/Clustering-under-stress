"""Entry point: builds the app and wires up each component's callbacks.

Run:  python app.py   then open http://127.0.0.1:8050
See README.md for what the page does.
"""

from dash import Dash

import layout # builds the page layout
from components import (clustering_controls, dataset_controls, help_panel,  # individual page components
                        metrics_panel, scatter_panel)

app = Dash(__name__, title="Clustering Metrics Under Stress")
server = app.server  # for gunicorn / deployment
app.layout = layout.build()

# Each component registers its own callbacks against the shared app.
dataset_controls.register_callbacks(app)
clustering_controls.register_callbacks(app)
scatter_panel.register_callbacks(app)
metrics_panel.register_callbacks(app)
help_panel.register_callbacks(app)

if __name__ == "__main__":
    app.run(debug=False, port=8050)