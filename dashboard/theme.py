"""Shared colour palette and style constants."""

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

CARD = {"background": PANEL, "border": f"1px solid {LINE}", "borderRadius": "12px",
        "padding": "18px 20px", "boxShadow": "0 1px 2px rgba(16,24,40,.04)"}


def cluster_color(label):
    """Point-cloud colour for a cluster id (grey for noise / -1)."""
    return NOISE_COL if int(label) == -1 else CLUSTER_COLORS[int(label) % len(CLUSTER_COLORS)]
