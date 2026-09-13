"""Component id constants shared across modules."""

# Dataset controls (components/dataset_controls.py)
DIM_MODE = "dim-mode"
FAMILY = "family"
FAMILY_DESC = "family-desc"
PARAM_CONTAINER = "param-container"
PARAM_TYPE = "param"          # pattern-matched id: {"type": PARAM_TYPE, "key": ...}
PARAM_VAL_TYPE = "param-val"  # pattern-matched id: {"type": PARAM_VAL_TYPE, "key": ...}

# Clustering controls (components/clustering_controls.py)
ALGORITHM = "algorithm"
ALGORITHM_DESC = "algorithm-desc"
N_CLUSTERS = "n-clusters"
MIN_CLUSTER_SIZE = "min-cluster-size"

# Scatter panel (components/scatter_panel.py)
VIEW_MODE = "view-mode"
SCATTER = "scatter"
SCATTER_CAPTION = "scatter-caption"

# Help overlay (components/help_panel.py)
HELP_OPEN = "help-open"
HELP_CLOSE = "help-close"
HELP_DISMISS = "help-dismiss"
HELP_OVERLAY = "help-overlay"

# Metrics panel (components/metrics_panel.py)
INTERNAL_TABLE = "internal-table"
EXTERNAL_TABLE = "external-table"
COMPARE_TABLE = "compare-table"
