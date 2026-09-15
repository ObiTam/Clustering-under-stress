# Clustering Metrics Under Stress — Interactive Dashboard

A [Dash](https://dash.plotly.com/) app that turns the fixed 3 × 3 experiment grids of [Clustering-Under-Stress.ipynb](../Clustering-Under-Stress.ipynb) into something you can move continuously. 

Instead of nine pre-generated variants per family, you drag a slider to adjust separation, spread, ring offset, background noise and the dataset is regenerated, reclustered and rescored on every change.

The point is to make the central findings of the project **visible in real time**: watch a partition stay correct while Silhouette collapses, or fall apart while Silhouette climbs.


```bash
pip install -r Requirements.txt
python app.py          # then open http://127.0.0.1:8050
```

alternatively visit on [website](https://clustering-under-stress.onrender.com/)

---

## What the page shows

```
┌────────────────────────┬───────────────────────────────────────────────┐
│ SIDEBAR                │  Colouring toggle: TRUE · PREDICTED · BOTH    │
│  Plot dimension 2D/3D  │  Scatter plot(s) (2D, or rotatable 3D)        │
│  Dataset family        ├───────────────────────────────────────────────┤
│  Family sliders        │  "Please wait" note on update lag             │
│  Algorithm             ├───────────────────────────┬───────────────────┤
│  k / min cluster size  │  Internal metrics         │ External metrics  │
│                        ├───────────────────────────┴───────────────────┤
│                        │  All six algorithms on the current dataset    │
└────────────────────────┴───────────────────────────────────────────────┘
```

The layout is responsive (breakpoints in `assets/tooltips.css`). Below 1000px wide, the sidebar, plot and metric cards stack into one column, and below 700px the side-by-side plots stack too. Metric tables keep their natural width and scroll sideways inside their card rather than squashing.

**Scatter panel** — the current dataset, coloured by ground truth, by the selected algorithm's predictions, or both side by side. The toggle is at the top of the plot card. Noise (`-1`) is drawn as grey crosses. 3D families render as a rotatable Plotly scene. Side by side draws two figures, so each update costs roughly twice the rendering time in the browser. With 3D data that means two WebGL scenes, which is the heaviest thing the page does.

**Internal metrics** — Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn and DBCV, with an arrow marking the good direction. Crucially there are **two columns**: the score the algorithm's partition earns, and the score the *ground-truth labelling itself* earns on the same points. Where a method labels points as noise, values are shown as `excluding noise (including noise)`.

**External metrics** — ARI and NMI for the current algorithm, colour-coded (green ≥ 0.75, amber, red < 0.4), plus the true and predicted noise percentages. These are the reference: they know the ground truth, so they say what the partition really got right.

**All algorithms** — every one of the six reclustered on the current dataset, with the predicted cluster count and Silhouette / DBCV / Dunn / ARI / NMI. The best value in each column is highlighted, so a column where the internal winner is not the external winner is a disagreement you can see at a glance.

---

## Finding your way around

Two layers of explanation are built into the page, both driven by `docs.py`:

- **Hover icons.** Every control, card heading and metric name carries a small `?`. Hovering (or tab-focusing) it explains what the control does, what a metric measures, its range and which direction is good.
- **Help & guide.** The button in the top-right of the header opens a full overlay: what the dashboard is for, a five-step walkthrough, a reference entry for each of the six algorithms and each of the seven metrics — each with links to the relevant [scikit-learn](https://scikit-learn.org/stable/modules/clustering.html) documentation and [Wikipedia](https://en.wikipedia.org/wiki/Cluster_analysis) article — a note on reading the noise column, suggested experiments, and a glossary.

The algorithm dropdown also prints a one-line description and reference links for whichever method is currently selected.

---

## Controls

| Control | Effect |
|:--|:--|
| **Plot dimension** | Filters the dataset dropdown to the 2D or 3D families |
| **Dataset** | Which family to generate; the caption shows its natural cluster count |
| **Family sliders** | Family-specific structure knobs (below) — every family also has samples, background noise points and seed |
| **Algorithm** | KMeans · Spectral · OPTICS · HDBSCAN · Agglomerative · GMM |
| **Cluster count k** | Used by KMeans / Spectral / Agglomerative / GMM; resets to the family's natural count on dataset change |
| **Min cluster size** | Used by OPTICS / HDBSCAN, which infer their own cluster count |
| **Colour points by** (top of plot) | True labels · predicted labels · side by side |

Only the field the chosen algorithm actually uses is enabled — the other greys out, so the
UI can't imply a knob is in play when it isn't.

### Dataset families and their structure sliders

| Family | Dim | Clusters | Structure sliders |
|:--|:--:|:--:|:--|
| Gaussian Blobs | 2 | 3 | Separation (1–10), cluster spread σ (0.2–3.0) |
| Moon Structures | 2 | 2 | Separation (0 = overlapping), moon noise, spread/scale |
| Lines in Space | 2 | 4 | Tip shift % (cap separation), line width fraction |
| Rings in Space | 2 | 2 | Inner ring offset (0 = concentric), ring width |
| Planes · Cylinder · Torus | 3 | 4 | Plane separation, cylinder height, top plane tilt, surface thickness |
| Gaussian Blobs (3D) | 3 | 4 | Separation of the four tetrahedral centres, cluster spread σ |

Each family's sliders sweep the same stressors the notebook's 3 × 3 grid samples at three fixed points — the dashboard just makes that axis continuous. 
Some worthwhile places to land: rings at offset 0 (K-Means cannot separate clusters that share a centroid, but check what Silhouette thinks of the split it produces); moons at separation 0; lines with a wide width fraction, where Dunn's max-diameter denominator dominates; any family with background noise raised, comparing the `excl (incl)` internal figures.

---

## Code layout

```
app.py                  Creates the Dash app, builds the layout, registers callbacks
layout.py               Page skeleton: header, sidebar + main grid, footer
theme.py                Palette, fonts, card style, cluster colours
ids.py                  Component id constants shared across modules
data_cache.py           lru_cache'd dataset/prediction generation + input plumbing
helper.py               The science: generators, clusterers, metrics, formatting
docs.py                 Explanatory copy + scikit-learn / Wikipedia reference links
components/
  dataset_controls.py   Dimension, family, family sliders
  clustering_controls.py Algorithm, k, min cluster size
  scatter_panel.py      Colouring radio, the plot, its callback
  metrics_panel.py      The three metric tables and their callback
  help_panel.py         The "?" hover tooltips and the Help & guide overlay
assets/tooltips.css     Tooltip and overlay styling (Dash serves assets/ itself)
Requirements.txt
```

Everything is recomputed live. Two `lru_cache` layers in `data_cache.py` keep that affordable: one on datasets keyed by `(family, params)`, one on predictions keyed by `(family, params, algorithm, k, min_cluster_size)`. So the comparison table's six fits are shared with the scatter and the single-algorithm tables in the same round-trip, and moving a slider back to a previous value is instant. Spectral clustering and OPTICS are the slow paths — at large sample counts the comparison table is what you are waiting on.

---

## Deployment

`app.py` exposes `server = app.server` for WSGI hosting, and `gunicorn` is pinned in `Requirements.txt`:

```bash
gunicorn app:server
```