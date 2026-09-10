"""Cached dataset/prediction generation, shared by every callback."""

from functools import lru_cache

import helper as cc


@lru_cache(maxsize=256)
def get_dataset(family, params_key):
    """(X, y_true) for a family + params."""
    params = dict(params_key)
    return cc.generate_dataset(family, params)


@lru_cache(maxsize=1024)
def get_prediction(family, params_key, algorithm, k, min_cluster_size):
    X, _ = get_dataset(family, params_key)
    return cc.run_algorithm(X, algorithm, n_clusters=k, min_samples=min_cluster_size)


def params_key(params):
    """Hashable, order-stable form of a params dict, for use as a cache key."""
    return tuple(sorted((key, float(value)) for key, value in params.items()))


def params_from_slider_inputs(family, param_values, param_ids):
    """Slider values for the mounted sliders, falling back to spec defaults."""
    fam = cc.DATASET_FAMILIES[family]
    # Start from defaults, then overlay only keys valid for this family: on the
    # frame after a family switch the old family's sliders are still mounted.
    params = {spec["key"]: spec["default"] for spec in fam["params"]}
    valid = set(params)
    for param_id, value in zip(param_ids or [], param_values or []):
        if value is not None and param_id["key"] in valid:
            params[param_id["key"]] = value
    return params


def resolve_clustering_params(family, k, mcs):
    """Coerce the k / min-cluster-size inputs, defaulting when a field is empty."""
    fam = cc.DATASET_FAMILIES[family]
    k = int(k) if k else fam["n_clusters"]
    mcs = int(mcs) if mcs else cc.MIN_CLUSTER_SIZE
    return k, mcs
