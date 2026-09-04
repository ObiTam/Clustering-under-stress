import os
import warnings

import numpy as np
from scipy.spatial.distance import pdist, cdist

from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import (
    KMeans, SpectralClustering, OPTICS, HDBSCAN, AgglomerativeClustering,
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score,
)

from hdbscan.validity import validity_index as dbcv_score

os.environ.setdefault("OMP_NUM_THREADS", "2")  # KMeans/MKL leak workaround

# --------------------------------------------------------------------------- #
# Global defaults
# --------------------------------------------------------------------------- #
SEED = 12
SAMPLES = 400
MIN_CLUSTER_SIZE = 20

ALGORITHM_NAMES = ["KMeans", "Spectral", "OPTICS", "HDBSCAN", "Agglomerative", "GMM"]

INTERNAL_METRICS = ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Dunn", "DBCV"]
EXTERNAL_METRICS = ["ARI", "NMI"]

METRIC_DIRECTION = {
    "Silhouette": "higher",
    "Davies-Bouldin": "lower",
    "Calinski-Harabasz": "higher",
    "Dunn": "higher",
    "DBCV": "higher",
    "ARI": "higher",
    "NMI": "higher",
}


# --------------------------------------------------------------------------- #
# Noise helper
# --------------------------------------------------------------------------- #
def add_noise(features, labels, n_noise, seed=SEED):
    """Add uniformly distributed random background noise to a dataset.

    Noise points are labelled -1 in the ground truth.
    """
    if n_noise <= 0:
        return features, labels
    rng = np.random.default_rng(seed)
    noise = rng.uniform(
        low=features.min(axis=0),
        high=features.max(axis=0),
        size=(n_noise, features.shape[1]),
    )
    features = np.vstack([features, noise])
    labels = np.concatenate([labels, np.full(n_noise, -1)])
    return features, labels


# --------------------------------------------------------------------------- #
# Parameterised single-dataset generators
# --------------------------------------------------------------------------- #
def gen_gaussian_blobs(n_samples=SAMPLES, std=1.0, separation=6.0,
                       n_noise=0, seed=SEED):
    """Three Gaussian blobs on a triangle.

    separation scales the triangle radius (how far apart the centres are);
    std is the per-cluster spread. Small separation + large std -> overlap.
    """
    angles = np.array([90.0, 210.0, 330.0]) * np.pi / 180.0
    centres = separation * np.column_stack([np.cos(angles), np.sin(angles)])
    features, labels = make_blobs(
        n_samples=n_samples, centers=centres, cluster_std=std, random_state=seed,
    )
    features, labels = add_noise(features, labels, n_noise, seed=seed)
    return features, labels


def gen_moons(n_samples=SAMPLES, moon_noise=0.05, separation=0.5, spread=1.0,
              n_noise=0, seed=SEED):
    """Two interleaving half-moons.

    separation pulls the two moons apart along the diagonal (>0 separates,
    0 = classic overlapping moons); moon_noise is the sklearn observation
    noise; spread rescales the whole structure.
    """
    features, labels = make_moons(n_samples=n_samples, noise=moon_noise,
                                  random_state=seed)
    features[labels == 0] += [-separation, separation]
    features[labels == 1] += [separation, -separation]
    features *= spread
    features, labels = add_noise(features, labels, n_noise, seed=seed)
    return features, labels


def gen_lines(n_samples=SAMPLES, tip_shift=30.0, width_frac=0.10,
              n_noise=0, seed=SEED, cap_density_factor=1.15):
    """Four line-shaped clusters (an arrowhead 'stroke + two caps' plus a
    separate diagonal line).

    tip_shift is the percentage of each cap line trimmed from the tip
    (larger -> caps pull away from the arrow tip, clearer separation);
    width_frac is the line thickness as a fraction of length.
    """
    rng = np.random.default_rng(seed)

    def generate_line(start, end, n_points, tip_shift=0.0, width_frac=0.10):
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        direction = end - start
        length = np.linalg.norm(direction)
        if length == 0:
            return np.tile(start, (n_points, 1))
        unit_direction = direction / length
        new_length = length * (1.0 - tip_shift / 100.0)
        new_end = start + unit_direction * new_length
        perpendicular = np.array([-unit_direction[1], unit_direction[0]])
        position = rng.uniform(0.0, 1.0, n_points)
        points = start + np.outer(position, new_end - start)
        sigma = (width_frac * length) / 4.0
        offsets = rng.normal(0.0, sigma, n_points)
        points += np.outer(offsets, perpendicular)
        return points

    tip = np.array([4.0, 8.0])
    stroke_start = np.array([1.0, 1.0])
    upper_start = np.array([4.0, 3.0])
    lower_start = np.array([7.0, -1.0])
    separate_start = np.array([7.0, 3.0])
    separate_end = np.array([10.0, 7.0])

    stroke_len = np.linalg.norm(tip - stroke_start)
    upper_len = np.linalg.norm(tip - upper_start)
    lower_len = np.linalg.norm(tip - lower_start)
    separate_len = np.linalg.norm(separate_end - separate_start)

    long_len_total = stroke_len + separate_len
    cap_len_total = upper_len + lower_len
    rate = n_samples / (long_len_total + cap_density_factor * cap_len_total)

    n_stroke = max(int(round(rate * stroke_len)), 2)
    n_separate = max(int(round(rate * separate_len)), 2)
    n_upper = max(int(round(cap_density_factor * rate * upper_len)), 2)
    n_lower = max(int(round(cap_density_factor * rate * lower_len)), 2)

    line_1 = generate_line(stroke_start, tip, n_stroke, tip_shift, width_frac)
    line_2 = generate_line(upper_start, tip, n_upper, 0, width_frac)
    line_3 = generate_line(lower_start, tip, n_lower, tip_shift, width_frac)
    line_4 = generate_line(separate_start, separate_end, n_separate, 0, width_frac)

    features = np.vstack([line_1, line_2, line_3, line_4])
    labels = np.concatenate([
        np.full(len(line_1), 0), np.full(len(line_2), 1),
        np.full(len(line_3), 2), np.full(len(line_4), 3),
    ])
    features, labels = add_noise(features, labels, n_noise, seed=seed)
    return features, labels


def gen_rings(n_samples=SAMPLES, inner_offset_fraction=0.0, ring_width=0.30,
              n_noise=0, seed=SEED, inner_radius=2.0, outer_radius=5.0):
    """Two concentric-ish circular rings (non-convex structure).

    inner_offset_fraction displaces the inner ring from the shared centre
    (0 = concentric, 1 = inner ring's edge reaches the outer ring);
    ring_width is the radial thickness of each ring.
    """
    rng = np.random.default_rng(seed)

    def generate_ring(center, radius, n_points, width):
        center = np.asarray(center, dtype=float)
        theta = rng.uniform(0.0, 2.0 * np.pi, n_points)
        radii = radius + rng.normal(0.0, width, n_points)
        x = center[0] + radii * np.cos(theta)
        y = center[1] + radii * np.sin(theta)
        return np.column_stack([x, y])

    max_offset = outer_radius - inner_radius
    inner_center = np.array([inner_offset_fraction * max_offset, 0.0])

    n_outer = n_samples // 2
    n_inner = n_samples - n_outer
    outer_ring = generate_ring([0.0, 0.0], outer_radius, n_outer, ring_width)
    inner_ring = generate_ring(inner_center, inner_radius, n_inner, ring_width)

    features = np.vstack([outer_ring, inner_ring])
    labels = np.concatenate([np.full(len(outer_ring), 0),
                             np.full(len(inner_ring), 1)])
    features, labels = add_noise(features, labels, n_noise, seed=seed)
    return features, labels


# --------------------------------------------------------------------------- #
# 3D generators
# --------------------------------------------------------------------------- #
# Fixed geometry for the Planes / Cylinder / Torus family (from the notebook).
_PLANE_R   = 6.0    # disk radius for both planes
_CYL_R     = 0.8    # cylinder surface radius
_TORUS_MAJ = 4.5    # torus major radius (Z-axis -> tube centre)
_TORUS_MIN = 0.40   # torus minor (tube) radius


def gen_shapes_3d(n_samples=SAMPLES, plane_z=4.5, cyl_half_height=3.0,
                  tilt_deg=10.0, thickness=1.0, n_noise=0, seed=SEED):
    """Planes / Cylinder / Torus - four nested 3D manifolds.

    Labels: 0 = bottom plane, 1 = top plane, 2 = cylinder, 3 = torus.

    plane_z is the vertical offset of each plane from the origin and
    cyl_half_height the cylinder's extent along Z: lowering both packs the
    structures together. thickness scales the Gaussian spread of every
    surface, and tilt_deg rotates the top plane about the X axis.
    """
    rng = np.random.default_rng(seed)

    def _plane(n, z_center, tilt=0.0, t=0.12):
        """Uniform disk in XY with a small Gaussian Z-thickness."""
        r = np.sqrt(rng.uniform(0, 1, n)) * _PLANE_R
        theta = rng.uniform(0, 2 * np.pi, n)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        # tilt rotates the plane around X: z-shift = tan(alpha) * y
        z = z_center + np.tan(np.deg2rad(tilt)) * y + rng.normal(0, t, n)
        return np.column_stack([x, y, z])

    def _cylinder(n, half_height, t=0.12):
        """Thin cylindrical shell of radius _CYL_R along Z."""
        theta = rng.uniform(0, 2 * np.pi, n)
        z = rng.uniform(-half_height, half_height, n)
        r = _CYL_R + rng.normal(0, t, n)
        return np.column_stack([r * np.cos(theta), r * np.sin(theta), z])

    def _torus(n, t=0.06):
        """Torus centred at the origin with its tube axis along Z."""
        theta = rng.uniform(0, 2 * np.pi, n)
        phi = rng.uniform(0, 2 * np.pi, n)
        r = _TORUS_MIN + rng.normal(0, t, n)
        x = (_TORUS_MAJ + r * np.cos(phi)) * np.cos(theta)
        y = (_TORUS_MAJ + r * np.cos(phi)) * np.sin(theta)
        z = r * np.sin(phi)
        return np.column_stack([x, y, z])

    n_per = max(int(n_samples) // 4, 2)
    p1 = _plane(n_per, -plane_z, tilt=0.0,      t=0.12 * thickness)
    p2 = _plane(n_per, +plane_z, tilt=tilt_deg, t=0.12 * thickness)
    cy = _cylinder(n_per, cyl_half_height,      t=0.12 * thickness)
    to = _torus(n_per,                          t=0.06 * thickness)

    features = np.vstack([p1, p2, cy, to])
    labels = np.concatenate([
        np.full(n_per, 0), np.full(n_per, 1),
        np.full(n_per, 2), np.full(n_per, 3),
    ])
    features, labels = add_noise(features, labels, n_noise, seed=seed)
    return features, labels


def gen_gaussian_blobs_3d(n_samples=SAMPLES, std=1.0, separation=6.0,
                          n_noise=0, seed=SEED):
    """Four Gaussian blobs on the vertices of a regular tetrahedron.

    The convex 3D baseline: the shape every centroid-based method assumes.
    """
    tetra = np.array([
        [ 1.0,  1.0,  1.0],
        [ 1.0, -1.0, -1.0],
        [-1.0,  1.0, -1.0],
        [-1.0, -1.0,  1.0],
    ]) / np.sqrt(3.0)
    centres = separation * tetra
    features, labels = make_blobs(
        n_samples=n_samples, centers=centres, cluster_std=std, random_state=seed,
    )
    features, labels = add_noise(features, labels, n_noise, seed=seed)
    return features, labels


# --------------------------------------------------------------------------- #
# Family registry: drives the UI. Each param is a slider spec.
# --------------------------------------------------------------------------- #
def _p(key, label, mn, mx, step, default, help=""):
    return dict(key=key, label=label, min=mn, max=mx, step=step,
                default=default, help=help)


DATASET_FAMILIES = {
    "gaussian": {
        "label": "Gaussian Blobs",
        "generator": gen_gaussian_blobs,
        "n_clusters": 3,
        "dim": 2,
        "params": [
            _p("n_samples", "Samples", 100, 1500, 50, 400, "Points before noise"),
            _p("separation", "Separation", 1.0, 10.0, 0.5, 6.0,
               "How far apart the three centres sit"),
            _p("std", "Cluster spread (std)", 0.2, 3.0, 0.1, 1.0,
               "Per-cluster standard deviation"),
            _p("n_noise", "Background noise pts", 0, 400, 10, 0,
               "Uniform noise points labelled -1"),
            _p("seed", "Seed", 0, 100, 1, SEED, "Random seed"),
        ],
    },
    "moons": {
        "label": "Moon Structures",
        "generator": gen_moons,
        "n_clusters": 2,
        "dim": 2,
        "params": [
            _p("n_samples", "Samples", 100, 1500, 50, 400, "Points before noise"),
            _p("separation", "Separation", 0.0, 1.0, 0.05, 0.4,
               "Pulls the two moons apart (0 = overlapping)"),
            _p("moon_noise", "Moon noise", 0.0, 0.3, 0.01, 0.05,
               "Observation noise on the moon shape"),
            _p("spread", "Spread (scale)", 0.5, 2.5, 0.1, 1.0,
               "Rescales the whole structure"),
            _p("n_noise", "Background noise pts", 0, 400, 10, 0,
               "Uniform noise points labelled -1"),
            _p("seed", "Seed", 0, 100, 1, SEED, "Random seed"),
        ],
    },
    "lines": {
        "label": "Lines in Space",
        "generator": gen_lines,
        "n_clusters": 4,
        "dim": 2,
        "params": [
            _p("n_samples", "Samples", 100, 1500, 50, 400, "Points before noise"),
            _p("tip_shift", "Tip shift %", 0.0, 60.0, 5.0, 30.0,
               "Trims cap lines from the tip (higher = clearer separation)"),
            _p("width_frac", "Line width frac", 0.02, 0.30, 0.01, 0.10,
               "Line thickness as a fraction of length"),
            _p("n_noise", "Background noise pts", 0, 400, 10, 0,
               "Uniform noise points labelled -1"),
            _p("seed", "Seed", 0, 100, 1, SEED, "Random seed"),
        ],
    },
    "rings": {
        "label": "Rings in Space",
        "generator": gen_rings,
        "n_clusters": 2,
        "dim": 2,
        "params": [
            _p("n_samples", "Samples", 100, 1500, 50, 400, "Points before noise"),
            _p("inner_offset_fraction", "Inner ring offset", 0.0, 1.0, 0.05, 0.0,
               "Displaces the inner ring (0 = concentric)"),
            _p("ring_width", "Ring width", 0.05, 1.0, 0.05, 0.30,
               "Radial thickness of each ring"),
            _p("n_noise", "Background noise pts", 0, 400, 10, 0,
               "Uniform noise points labelled -1"),
            _p("seed", "Seed", 0, 100, 1, 12, "Random seed"),
        ],
    },

    # ---------------------------- 3D families ---------------------------- #
    "shapes3d": {
        "label": "Planes \u00b7 Cylinder \u00b7 Torus",
        "generator": gen_shapes_3d,
        "n_clusters": 4,
        "dim": 3,
        "params": [
            _p("n_samples", "Samples", 100, 1500, 50, 400, "Points before noise"),
            _p("plane_z", "Plane separation", 1.0, 6.0, 0.1, 4.5,
               "Vertical offset of each plane from the origin"),
            _p("cyl_half_height", "Cylinder height", 1.0, 4.0, 0.1, 3.0,
               "Half-extent of the cylinder along Z"),
            _p("tilt_deg", "Top plane tilt", 0.0, 30.0, 1.0, 10.0,
               "Rotation of the upper plane about the X axis"),
            _p("thickness", "Surface thickness", 0.3, 3.0, 0.1, 1.0,
               "Scales the Gaussian spread of every surface"),
            _p("n_noise", "Background noise pts", 0, 400, 10, 0,
               "Uniform noise points labelled -1"),
            _p("seed", "Seed", 0, 100, 1, SEED, "Random seed"),
        ],
    },
    "gaussian3d": {
        "label": "Gaussian Blobs (3D)",
        "generator": gen_gaussian_blobs_3d,
        "n_clusters": 4,
        "dim": 3,
        "params": [
            _p("n_samples", "Samples", 100, 1500, 50, 400, "Points before noise"),
            _p("separation", "Separation", 1.0, 12.0, 0.5, 6.0,
               "How far apart the four tetrahedral centres sit"),
            _p("std", "Cluster spread (std)", 0.2, 3.0, 0.1, 1.0,
               "Per-cluster standard deviation"),
            _p("n_noise", "Background noise pts", 0, 400, 10, 0,
               "Uniform noise points labelled -1"),
            _p("seed", "Seed", 0, 100, 1, SEED, "Random seed"),
        ],
    },
}


def families_by_dim(dim):
    """Family keys whose data lives in `dim` dimensions (2 or 3)."""
    return [k for k, f in DATASET_FAMILIES.items() if f["dim"] == int(dim)]


def generate_dataset(family_key, params):
    """Call the family's generator with only the params it accepts."""
    fam = DATASET_FAMILIES[family_key]
    gen = fam["generator"]
    valid = {p["key"] for p in fam["params"]}
    kwargs = {k: v for k, v in params.items() if k in valid}
    # Cast the integer-valued knobs.
    for int_key in ("n_samples", "n_noise", "seed"):
        if int_key in kwargs:
            kwargs[int_key] = int(kwargs[int_key])
    features, labels = gen(**kwargs)
    return np.asarray(features), np.asarray(labels)


# --------------------------------------------------------------------------- #
# Clusterers 
# --------------------------------------------------------------------------- #
def make_clusterers(n_clusters, min_samples=MIN_CLUSTER_SIZE, seed=SEED):
    """Fresh clusterer instances for a given cluster count."""
    return {
        "KMeans": KMeans(n_clusters=n_clusters, random_state=seed, n_init=10),
        "Spectral": SpectralClustering(n_clusters=n_clusters, random_state=seed,
                                       affinity="nearest_neighbors", n_init=10),
        "OPTICS": OPTICS(min_samples=min_samples),
        "HDBSCAN": HDBSCAN(min_cluster_size=min_samples),
        "Agglomerative": AgglomerativeClustering(n_clusters=n_clusters, linkage="ward"),
        "GMM": GaussianMixture(n_components=n_clusters, random_state=seed, n_init=10),
    }


def run_algorithm(features, algorithm, n_clusters, min_samples=MIN_CLUSTER_SIZE,
                  seed=SEED):
    """Fit one algorithm and return predicted labels."""
    clusterer = make_clusterers(n_clusters, min_samples, seed)[algorithm]
    return np.asarray(clusterer.fit_predict(features))


# --------------------------------------------------------------------------- #
# Metrics 
# --------------------------------------------------------------------------- #
def dunn_index(features, labels):
    """Dunn (1974) index. Noise points (-1) are dropped first."""
    mask = labels != -1
    features, labels = features[mask], labels[mask]
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return np.nan
    clusters = [features[labels == lbl] for lbl in unique_labels]
    diam = max(pdist(c).max() if len(c) > 1 else 0.0 for c in clusters)
    if diam == 0:
        return np.nan
    inter = min(
        cdist(clusters[i], clusters[j]).min()
        for i in range(len(clusters))
        for j in range(i + 1, len(clusters))
    )
    return inter / diam

def dbcv_safe(features, labels):
    """DBCV via hdbscan.validity.validity_index. NaN if < 2 non-noise clusters."""
    if len(np.unique(labels[labels != -1])) < 2:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        try:
            return dbcv_score(features.astype(np.float64), labels)
        except (ValueError, ZeroDivisionError):
            return np.nan

def internal_metrics(features, predictions):
    """Silhouette, Davies-Bouldin, Calinski-Harabasz (each a
    (without_noise, with_noise) tuple), plus Dunn and DBCV (floats)."""
    def scores(features_s, predictions_s):
        n_labels = len(set(predictions_s.tolist()))
        if 2 <= n_labels <= len(features_s) - 1:
            return (silhouette_score(features_s, predictions_s),
                    davies_bouldin_score(features_s, predictions_s),
                    calinski_harabasz_score(features_s, predictions_s))
        return np.nan, np.nan, np.nan

    mask = predictions != -1
    has_noise = bool((~mask).any())
    sil_wn, db_wn, ch_wn = scores(features, predictions)

    if not has_noise:
        sil_nn, db_nn, ch_nn = sil_wn, db_wn, ch_wn
    elif mask.sum() == 0:
        sil_nn = db_nn = ch_nn = np.nan
    else:
        sil_nn, db_nn, ch_nn = scores(features[mask], predictions[mask])

    return {
        "Silhouette": (sil_nn, sil_wn),
        "Davies-Bouldin": (db_nn, db_wn),
        "Calinski-Harabasz": (ch_nn, ch_wn),
        "Dunn": dunn_index(features, predictions),
        "DBCV": dbcv_safe(features, predictions),
    }

def external_metrics(true_labels, predictions):
    """ARI and NMI, with true-noise points dropped before scoring."""
    n = len(true_labels)
    true_noise_pct = 100.0 * np.mean(true_labels == -1) if n else np.nan
    pred_noise_pct = 100.0 * np.mean(predictions == -1) if n else np.nan
    mask = (true_labels != -1)
    if mask.sum() < 2:
        ari, nmi = np.nan, np.nan
    else:
        ari = adjusted_rand_score(true_labels[mask], predictions[mask])
        nmi = normalized_mutual_info_score(true_labels[mask], predictions[mask])
    return {"ARI": ari, "NMI": nmi,
            "True Noise %": true_noise_pct, "Pred Noise %": pred_noise_pct}

def evaluate_clustering(features, true_labels, predictions):
    """Combine internal and external metrics into one dict."""
    return {**internal_metrics(features, predictions),
            **external_metrics(true_labels, predictions)}


# --------------------------------------------------------------------------- #
# Display formatting 
# --------------------------------------------------------------------------- #
def _fmt1(v):
    return "NaN" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.3f}"


def format_metric_cell(value):
    """(without_noise, with_noise) tuple -> 'wn (with)' when they differ,
    else a single 3-dp string. Plain floats -> 3-dp string."""
    if isinstance(value, tuple):
        without_noise, with_noise = value
        same = (without_noise == with_noise or
                (isinstance(without_noise, float) and np.isnan(without_noise)
                 and isinstance(with_noise, float) and np.isnan(with_noise)))
        return _fmt1(with_noise) if same else f"{_fmt1(without_noise)} ({_fmt1(with_noise)})"
    return _fmt1(value)


def n_predicted_clusters(labels):
    """Number of clusters a labelling contains, excluding the -1 noise label."""
    return int(len(np.unique(labels[labels != -1])))