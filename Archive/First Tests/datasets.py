"""
dataset_synthesis.py
=====================
Synthetic dataset generation module for "Clustering Metrics Under Stress".

Implements FR1: generate synthetic datasets with configurable structural
parameters (geometry, density ratio, noise proportion, n_samples, n_clusters).

Covers the core 2D dataset suite from Table 1 of the proposal:
    - Convex clusters          -> make_blobs
    - Non-convex (rings)       -> make_circles
    - Non-convex (moons)       -> make_moons
    - Varying density          -> custom script
    - High noise               -> make_blobs + noise

Plus a higher-dimensional generator for scalability / curse-of-dimensionality
experiments (Section 6.2, "For higher-dimensional datasets...").

All generators return (X, y) where X is (n_samples, n_features) and y is the
integer ground-truth label array (or None where not meaningful, e.g. pure
noise), so every dataset has ground truth available for external metrics
(ARI, NMI, AMI) as required by FR3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.utils import check_random_state


@dataclass
class DatasetSpec:
    """Metadata describing one generated dataset, kept alongside (X, y)."""
    name: str
    family: str          # e.g. "convex", "rings", "moons", "varying_density", "noise"
    n_samples: int
    n_features: int
    noise: float
    params: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core 2D dataset suite (Table 1)
# ---------------------------------------------------------------------------

def convex_clusters(n_samples=500, n_clusters=3, cluster_std=1.0,
                     n_features=2, random_state=42):
    """Baseline: isotropic Gaussian blobs. Most algorithms/metrics should
    perform well here -- this is the sanity-check condition."""
    X, y = make_blobs(
        n_samples=n_samples, centers=n_clusters, cluster_std=cluster_std,
        n_features=n_features, random_state=random_state,
    )
    spec = DatasetSpec("convex_clusters", "convex", n_samples, n_features,
                        noise=0.0, params={"n_clusters": n_clusters, "cluster_std": cluster_std})
    return X, y, spec


def non_convex_rings(n_samples=500, factor=0.5, noise=0.05, random_state=42):
    """Concentric rings. K-means is expected to fail here (Table 1) since
    it assumes convex, isotropic clusters."""
    X, y = make_circles(n_samples=n_samples, factor=factor, noise=noise,
                         random_state=random_state)
    spec = DatasetSpec("non_convex_rings", "rings", n_samples, 2, noise,
                        params={"factor": factor})
    return X, y, spec


def non_convex_moons(n_samples=500, noise=0.05, random_state=42):
    """Two interleaving half-moons -- checks consistency of non-convex
    failure modes alongside the rings dataset (Table 1)."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    spec = DatasetSpec("non_convex_moons", "moons", n_samples, 2, noise, params={})
    return X, y, spec


def varying_density(n_samples=500, n_clusters=3, density_ratio=4.0,
                     n_features=2, random_state=42):
    """
    Custom generator for varying-density clusters (Table 1: 'Custom script').

    density_ratio controls the spread between the tightest and loosest
    cluster's std, i.e. cluster i has std = base_std * density_ratio**(i/(k-1)).
    This directly stresses density-based methods (DBSCAN) and metrics that
    assume homogeneous within-cluster dispersion (Davies-Bouldin).
    """
    rng = check_random_state(random_state)
    base_std = 0.5
    stds = [base_std * (density_ratio ** (i / max(n_clusters - 1, 1)))
            for i in range(n_clusters)]

    # unequal sample allocation is optional; keep sizes equal by default
    per_cluster = n_samples // n_clusters
    sizes = [per_cluster] * n_clusters
    sizes[-1] += n_samples - sum(sizes)

    # make_blobs requires explicit center coordinates when n_samples is a
    # per-cluster list, so centers are placed on a circle and passed directly.
    angles = np.linspace(0, 2 * np.pi, n_clusters, endpoint=False)
    radius = 6.0
    centers = np.zeros((n_clusters, n_features))
    centers[:, 0] = radius * np.cos(angles)
    if n_features > 1:
        centers[:, 1] = radius * np.sin(angles)

    X, y = make_blobs(
        n_samples=sizes, centers=centers, cluster_std=stds,
        n_features=n_features, random_state=rng,
    )
    spec = DatasetSpec("varying_density", "varying_density", n_samples, n_features,
                        noise=0.0, params={"density_ratio": density_ratio, "stds": stds})
    return X, y, spec


def high_noise_blobs(n_samples=500, n_clusters=3, cluster_std=1.0,
                      noise_fraction=0.2, noise_scale=None, n_features=2,
                      random_state=42):
    """
    Convex blobs contaminated with a fraction of uniform background noise
    points (Table 1: 'make_blobs + noise'). Noise points are labelled -1
    so they can be excluded from, or included in, external-metric scoring
    as needed.
    """
    rng = check_random_state(random_state)
    n_noise = int(n_samples * noise_fraction)
    n_clean = n_samples - n_noise

    X_clean, y_clean = make_blobs(
        n_samples=n_clean, centers=n_clusters, cluster_std=cluster_std,
        n_features=n_features, random_state=rng,
    )

    if noise_scale is None:
        # scale noise to span the data's bounding box (with margin)
        span = X_clean.max(axis=0) - X_clean.min(axis=0)
        low = X_clean.min(axis=0) - 0.2 * span
        high = X_clean.max(axis=0) + 0.2 * span
    else:
        low, high = -noise_scale, noise_scale

    X_noise = rng.uniform(low=low, high=high, size=(n_noise, n_features))
    y_noise = np.full(n_noise, -1)

    X = np.vstack([X_clean, X_noise])
    y = np.concatenate([y_clean, y_noise])

    # shuffle so noise isn't trivially at the end
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    spec = DatasetSpec("high_noise_blobs", "noise", n_samples, n_features,
                        noise=noise_fraction,
                        params={"n_clusters": n_clusters, "cluster_std": cluster_std})
    return X, y, spec


# ---------------------------------------------------------------------------
# Higher-dimensional generator
# ---------------------------------------------------------------------------

def high_dimensional_clusters(n_samples=500, n_clusters=3, n_features=20,
                               cluster_std=1.0, n_informative=None,
                               random_state=42):
    """
    Generates clusters in a higher-dimensional feature space, optionally
    padding with uninformative (pure-noise) dimensions to emulate the
    curse of dimensionality.

    n_informative: number of features that actually carry cluster structure;
    the remaining (n_features - n_informative) columns are i.i.d. standard
    normal noise, uncorrelated with cluster identity. If None, all features
    are informative.
    """
    rng = check_random_state(random_state)
    n_informative = n_features if n_informative is None else n_informative
    n_informative = min(n_informative, n_features)

    X_info, y = make_blobs(
        n_samples=n_samples, centers=n_clusters, cluster_std=cluster_std,
        n_features=n_informative, random_state=rng,
    )

    n_pad = n_features - n_informative
    if n_pad > 0:
        X_pad = rng.normal(loc=0.0, scale=cluster_std, size=(n_samples, n_pad))
        X = np.hstack([X_info, X_pad])
    else:
        X = X_info

    spec = DatasetSpec("high_dimensional_clusters", "high_dim", n_samples,
                        n_features, noise=0.0,
                        params={"n_clusters": n_clusters, "n_informative": n_informative})
    return X, y, spec


# ---------------------------------------------------------------------------
# Convenience: build the full core suite in one call
# ---------------------------------------------------------------------------

def build_core_suite(n_samples=500, random_state=42):
    """Returns a dict {name: (X, y, spec)} for the five Table 1 conditions."""
    return {
        "convex_clusters":   convex_clusters(n_samples=n_samples, random_state=random_state),
        "non_convex_rings":  non_convex_rings(n_samples=n_samples, random_state=random_state),
        "non_convex_moons":  non_convex_moons(n_samples=n_samples, random_state=random_state),
        "varying_density":   varying_density(n_samples=n_samples, random_state=random_state),
        "high_noise_blobs":  high_noise_blobs(n_samples=n_samples, random_state=random_state),
    }


if __name__ == "__main__":
    suite = build_core_suite()
    for name, (X, y, spec) in suite.items():
        n_labels = len(set(y.tolist()))
        print(f"{name:20s} X={X.shape}  labels={n_labels}  spec={spec}")