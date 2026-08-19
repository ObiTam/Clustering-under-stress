"""
plotSuite.py
=======================
Plotting utilities for the synthetic dataset suite (datasets.py).

plot_dataset() draws a single (X, y) pair on a given axes:
    - y is None (or color_by_cluster=False) -> all points plotted in black.
    - y given                                -> one colour per cluster label,
                                                 with noise points (label -1)
                                                 drawn in black as 'x' marks.

For n_features == 2, points are plotted in the original coordinates.
For n_features > 2, PCA reduces to 2D for visualisation only (per
Section 6.2: "PCA will be used as the primary linear reduction method ...
for visualisation and interpretability purposes only").
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from datasets import build_core_suite, high_dimensional_clusters

N_SAMPLES = 300
RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).parent / "outputs"


def project_2d(X):
    """Return a 2D representation of X for plotting: identity if already
    2D, else PCA(n_components=2)."""
    if X.shape[1] == 2:
        return X
    return PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)


def plot_dataset(ax, X, y=None, title=None, color_by_cluster=True, s=12):
    """Scatter-plot one dataset onto `ax`.

    y=None or color_by_cluster=False -> every point in black.
    y given and color_by_cluster=True -> each cluster label gets its own
    colour (tab10 palette); points labelled -1 are treated as noise and
    drawn in black with an 'x' marker.
    """
    X2 = project_2d(X)

    if y is None or not color_by_cluster:
        ax.scatter(X2[:, 0], X2[:, 1], c="black", s=s, edgecolors="none")
    else:
        y = np.asarray(y)
        cluster_labels = sorted(set(y.tolist()) - {-1})
        cmap = plt.get_cmap("tab10")

        for i, lbl in enumerate(cluster_labels):
            mask = y == lbl
            ax.scatter(X2[mask, 0], X2[mask, 1], color=cmap(i % 10), s=s,
                       edgecolors="none", label=f"cluster {lbl}")

        noise_mask = y == -1
        if noise_mask.any():
            ax.scatter(X2[noise_mask, 0], X2[noise_mask, 1], color="black",
                       s=s, marker="x", label="noise")

    if title:
        ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_suite(suite, color_by_cluster=True, suptitle=None):
    """Plot every dataset in `suite` (dict name -> (X, y, spec)) in a single
    row of subplots, either all black or all coloured by cluster."""
    n = len(suite)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2))
    if n == 1:
        axes = [axes]

    for ax, (name, (X, y, spec)) in zip(axes, suite.items()):
        title = f"{name}\n(d={X.shape[1]})"
        plot_dataset(ax, X, y, title=title, color_by_cluster=color_by_cluster)

    if suptitle:
        fig.suptitle(suptitle)
    plt.tight_layout()
    return fig


def main():
    suite = build_core_suite(n_samples=N_SAMPLES, random_state=RANDOM_STATE)

    # add a high-dimensional example: 20 features, only 2 informative,
    # the rest pure noise dimensions
    suite["high_dimensional"] = high_dimensional_clusters(
        n_samples=N_SAMPLES, n_clusters=3, n_features=20,
        n_informative=2, random_state=RANDOM_STATE,
    )

    OUTPUT_DIR.mkdir(exist_ok=True)

    fig_raw = plot_suite(suite, color_by_cluster=False, suptitle="Raw (unlabeled) data")
    raw_path = OUTPUT_DIR / "dataset_suite_raw.png"
    fig_raw.savefig(raw_path, dpi=150)
    print(f"Saved {raw_path}")

    fig_clustered = plot_suite(suite, color_by_cluster=True, suptitle="Ground-truth clusters")
    clustered_path = OUTPUT_DIR / "dataset_suite_clustered.png"
    fig_clustered.savefig(clustered_path, dpi=150)
    print(f"Saved {clustered_path}")


if __name__ == "__main__":
    main()
