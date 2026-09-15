SKLEARN = "https://scikit-learn.org/stable/modules"
WIKI = "https://en.wikipedia.org/wiki"


# --------------------------------------------------------------------------- #
# Algorithms
# --------------------------------------------------------------------------- #
ALGORITHMS = {
    "KMeans": {
        "uses": "k",
        "short": "Splits the data into k round, equally-weighted blobs by "
                 "repeatedly moving k centres to the mean of their nearest points.",
        "long": "Fast and dependable when clusters are convex and similarly sized. "
                "It cannot represent elongated or nested shapes - every boundary it "
                "draws is a straight line halfway between two centres - and it labels "
                "every point, so it has no way to call anything noise.",
        "links": [("scikit-learn: k-means", f"{SKLEARN}/clustering.html#k-means"),
                  ("Wikipedia: k-means clustering", f"{WIKI}/K-means_clustering")],
    },
    "Spectral": {
        "uses": "k",
        "short": "Builds a nearest-neighbour graph, embeds it with the graph "
                 "Laplacian's eigenvectors, then runs k-means in that space.",
        "long": "Because it clusters connectivity rather than raw distance it "
                "handles moons, rings and other non-convex shapes that defeat "
                "k-means. The cost is speed and sensitivity: the neighbourhood graph "
                "has to actually connect each true cluster, so heavy background "
                "noise or bridging points can merge them.",
        "links": [("scikit-learn: spectral clustering",
                   f"{SKLEARN}/clustering.html#spectral-clustering"),
                  ("Wikipedia: spectral clustering", f"{WIKI}/Spectral_clustering")],
    },
    "OPTICS": {
        "uses": "min cluster size",
        "short": "Density-based. Orders points by how reachable they are and "
                 "extracts clusters from the valleys in that ordering.",
        "long": "A generalisation of DBSCAN that copes with clusters of differing "
                "density, and one of the two methods here that can label a point as "
                "noise (-1). It finds the number of clusters itself, so the k field "
                "is ignored; min cluster size is the dial that matters.",
        "links": [("scikit-learn: OPTICS", f"{SKLEARN}/clustering.html#optics"),
                  ("Wikipedia: OPTICS algorithm", f"{WIKI}/OPTICS_algorithm")],
    },
    "HDBSCAN": {
        "uses": "min cluster size",
        "short": "Hierarchical density clustering: builds a full density tree, then "
                 "keeps whichever branches persist over the widest density range.",
        "long": "Usually the strongest of the density methods - it picks its own "
                "cluster count, tolerates varying density, and marks sparse points "
                "as noise (-1). Raise min cluster size and small structures get "
                "absorbed into the noise label rather than kept.",
        "links": [("scikit-learn: HDBSCAN", f"{SKLEARN}/clustering.html#hdbscan"),
                  ("Wikipedia: DBSCAN (the parent method)", f"{WIKI}/DBSCAN")],
    },
    "Agglomerative": {
        "uses": "k",
        "short": "Bottom-up merging: starts with every point alone and repeatedly "
                 "fuses the two clusters that raise within-cluster variance least "
                 "(Ward linkage), stopping at k.",
        "long": "Deterministic and easy to reason about, and Ward linkage biases it "
                "towards compact, similarly-sized clusters - much like k-means, but "
                "without the random restarts. It labels every point, so no noise.",
        "links": [("scikit-learn: hierarchical clustering",
                   f"{SKLEARN}/clustering.html#hierarchical-clustering"),
                  ("Wikipedia: hierarchical clustering",
                   f"{WIKI}/Hierarchical_clustering")],
    },
    "GMM": {
        "uses": "k",
        "short": "Fits k Gaussian components by expectation-maximisation and "
                 "assigns each point to its most probable component.",
        "long": "A soft, probabilistic relative of k-means. Because each component "
                "has its own covariance it can model stretched and rotated ellipses "
                "that k-means would cut in half - but it still assumes every cluster "
                "is roughly Gaussian, and it labels every point.",
        "links": [("scikit-learn: Gaussian mixture models",
                   "https://scikit-learn.org/stable/modules/mixture.html"),
                  ("Wikipedia: mixture model", f"{WIKI}/Mixture_model")],
    },
}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
METRICS = {
    "Silhouette": {
        "kind": "internal",
        "range": "-1 to 1, higher is better",
        "short": "Per point: how much closer it sits to its own cluster than to the "
                 "nearest rival cluster, averaged over all points.",
        "long": "The default reach-for internal score. It rewards compact, "
                "well-separated, roughly convex clusters, which means it "
                "systematically favours k-means-shaped answers and can rate a "
                "correct moons or rings solution poorly.",
        "links": [("scikit-learn: silhouette_score",
                   f"{SKLEARN}/clustering.html#silhouette-coefficient"),
                  ("Wikipedia: silhouette", f"{WIKI}/Silhouette_(clustering)")],
    },
    "Davies-Bouldin": {
        "kind": "internal",
        "range": "0 upwards, lower is better",
        "short": "Average, over clusters, of the worst-case ratio between "
                 "within-cluster spread and between-cluster centre distance.",
        "long": "Cheap to compute and easy to read, but centroid-based, so it shares "
                "the silhouette's bias towards spherical clusters. Note the "
                "direction - this is the one metric here where lower wins.",
        "links": [("scikit-learn: davies_bouldin_score",
                   f"{SKLEARN}/clustering.html#davies-bouldin-index"),
                  ("Wikipedia: Davies-Bouldin index",
                   f"{WIKI}/Davies%E2%80%93Bouldin_index")],
    },
    "Calinski-Harabasz": {
        "kind": "internal",
        "range": "0 upwards, higher is better (unbounded)",
        "short": "Ratio of between-cluster dispersion to within-cluster dispersion, "
                 "scaled by the degrees of freedom.",
        "long": "Also called the variance-ratio criterion. It is unbounded, so the "
                "number only means something compared against other labellings of "
                "the same data - never across datasets.",
        "links": [("scikit-learn: calinski_harabasz_score",
                   f"{SKLEARN}/clustering.html#calinski-harabasz-index"),
                  ("Wikipedia: internal cluster evaluation",
                   f"{WIKI}/Cluster_analysis#Internal_evaluation")],
    },
    "Dunn": {
        "kind": "internal",
        "range": "0 upwards, higher is better",
        "short": "Smallest gap between any two clusters, divided by the largest "
                 "cluster diameter.",
        "long": "A pure worst-case measure: one bridging point between two clusters, "
                "or one straggler stretching a diameter, collapses the whole score. "
                "That makes it very sensitive to noise - which is exactly what makes "
                "it interesting to watch here. Noise points (-1) are dropped first.",
        "links": [("Wikipedia: Dunn index", f"{WIKI}/Dunn_index"),
                  ("scikit-learn: clustering evaluation overview",
                   f"{SKLEARN}/clustering.html#clustering-performance-evaluation")],
    },
    "DBCV": {
        "kind": "internal",
        "range": "-1 to 1, higher is better",
        "short": "Density-Based Clustering Validation: compares the sparsest point "
                 "inside each cluster against the densest region between clusters.",
        "long": "Built for density methods, so unlike the silhouette it can reward a "
                "correct answer on moons, rings and other arbitrary shapes, and it "
                "understands noise labels natively. Returns NaN when fewer than two "
                "non-noise clusters exist.",
        "links": [("hdbscan docs: validity_index",
                   "https://hdbscan.readthedocs.io/en/latest/api.html"
                   "#hdbscan.validity.validity_index"),
                  ("Moulavi et al. (2014), the original DBCV paper",
                   "https://doi.org/10.1137/1.9781611973440.96")],
    },
    "ARI": {
        "kind": "external",
        "range": "about 0 for random, 1 for a perfect match",
        "short": "Adjusted Rand Index: agreement between predicted and true labels "
                 "over all pairs of points, corrected for chance.",
        "long": "Counts how often two points that share a true cluster also share a "
                "predicted one. The chance correction means a random labelling "
                "scores about 0 rather than something misleadingly positive, so it "
                "is safe to compare across different cluster counts.",
        "links": [("scikit-learn: adjusted_rand_score",
                   f"{SKLEARN}/clustering.html#rand-index"),
                  ("Wikipedia: Rand index", f"{WIKI}/Rand_index")],
    },
    "NMI": {
        "kind": "external",
        "range": "0 to 1, higher is better",
        "short": "Normalized Mutual Information: how much knowing the predicted "
                 "label tells you about the true label, scaled to 0-1.",
        "long": "Information-theoretic rather than pair-counting, and more forgiving "
                "than ARI when an algorithm splits one true cluster into several "
                "clean pieces. Reading it beside ARI shows whether a low score comes "
                "from over-splitting or from genuine mixing.",
        "links": [("scikit-learn: normalized_mutual_info_score",
                   f"{SKLEARN}/clustering.html#mutual-information-based-scores"),
                  ("Wikipedia: mutual information", f"{WIKI}/Mutual_information")],
    },
}


# --------------------------------------------------------------------------- #
# Controls - the text behind each hover icon
# --------------------------------------------------------------------------- #
CONTROLS = {
    "dim_mode": "Switches between the 2D and the 3D dataset families. The dataset "
                "dropdown below reloads to show only shapes of that dimension, and "
                "3D plots can be dragged to rotate.",
    "family": "The shape of the synthetic data. Each family stresses the metrics in "
              "a different way: blobs are the easy case the metrics were designed "
              "for, moons and rings are non-convex, lines and planes are elongated.",
    "params": "These sliders reshape the current dataset live. Drag one and every "
              "plot and score below recomputes for the new data.",
    "algorithm": "Which clustering method to fit and show in the scatter and in the "
                 "two upper metric tables. The comparison table at the bottom always "
                 "fits all six, so this choice only changes what is shown up here.",
    "n_clusters": "The number of clusters to look for. Only k-based methods use it "
                  "(KMeans, Spectral, Agglomerative, GMM); the field greys out for "
                  "OPTICS and HDBSCAN, which decide the count themselves. It resets "
                  "to the dataset's natural count when you switch dataset.",
    "min_cluster_size": "The smallest group the density methods (OPTICS, HDBSCAN) "
                        "will accept as a cluster. Raise it and small structures get "
                        "swallowed into the noise label; lower it and the methods "
                        "start splitting off fragments.",
    "view_mode": "Colours the scatter by the ground-truth labels or by the chosen "
                 "algorithm's predictions, or shows both next to each other. The "
                 "metric tables always score the prediction, so this toggle only "
                 "changes the picture - compare the two to see where an algorithm "
                 "went wrong. Side by side draws two plots, so it updates a little "
                 "more slowly, especially for 3D datasets.",
    "internal_table": "Internal metrics judge a labelling on geometry alone, with no "
                      "access to the truth - the only kind available on real, "
                      "unlabelled data. The ground-truth column shows what the true "
                      "labelling itself scores, which is the honest ceiling: when an "
                      "algorithm beats it, the metric is preferring the wrong answer.",
    "external_table": "External metrics compare the prediction against the true "
                      "labels, so they can only be computed on synthetic or "
                      "hand-labelled data. Points that are truly noise are dropped "
                      "before scoring.",
    "compare_table": "Every algorithm refitted on the current dataset with the "
                     "current settings. The best value in each column is highlighted "
                     "- all of them, when there is a tie. Watch how often the "
                     "internal metrics crown a different winner than ARI and NMI do.",
    "noise_note": "Methods that emit noise (OPTICS, HDBSCAN) get two numbers: the "
                  "first excludes the points they discarded as noise, the bracketed "
                  "one treats all noise as a single extra cluster. Ranking and "
                  "highlighting use the first, excluding-noise value.",
}


# --------------------------------------------------------------------------- #
# Help overlay - the getting-started walkthrough
# --------------------------------------------------------------------------- #
WHAT_IT_IS = (
    "This dashboard asks one question: when clustering gets hard, do the metrics we "
    "use to judge clustering still tell the truth? You build a synthetic dataset "
    "whose correct answer is known, deform it until it is genuinely difficult, run "
    "six clustering algorithms over it, and watch which metrics keep pointing at the "
    "right answer and which quietly stop."
)

QUICK_START = [
    ("Pick a dataset and reshape it",
     "Choose a family in the sidebar, then drag its sliders. Separation, background "
     "noise points and spread are the ones that bite. Everything below recomputes as "
     "you drag."),
    ("Choose an algorithm",
     "The scatter and the two upper metric tables follow this choice. k-based "
     "methods use the cluster count k; OPTICS and HDBSCAN use min cluster size "
     "instead, and the unused field greys itself out."),
    ("Compare truth against prediction",
     "Use the toggle at the top of the plot to switch between true and predicted "
     "labels, or pick Side by side to see both at once, and spot exactly which "
     "points an algorithm misplaced. Grey crosses are points a method called noise."),
    ("Read the metrics against the ground-truth column",
     "In the internal table, the ground-truth column is what the correct labelling "
     "itself scores. If an algorithm scores higher than the truth does, that metric "
     "has been fooled - the headline finding this dashboard is built to show."),
    ("Cross-check with the comparison table",
     "The bottom table refits all six algorithms on the current data. When the "
     "silhouette winner and the ARI winner disagree, you have found a case where the "
     "internal metric would have led you to the wrong algorithm."),
]

THINGS_TO_TRY = [
    "Set Gaussian Blobs to low separation and watch every internal metric fall while "
    "ARI stays high - the clusters are still correctly recovered, they are just no "
    "longer well separated. Separation and correctness are not the same thing.",
    "Run KMeans on Moon Structures. It earns a respectable silhouette for an answer "
    "that is visibly wrong, while DBCV and ARI both reject it.",
    "Push background noise points up on any family. Dunn collapses first - it is a "
    "worst-case ratio, so a single bridging point is enough to ruin it.",
    "Give a k-based method the wrong k on Rings in Space, then compare ARI against "
    "NMI: NMI stays higher, because over-splitting costs it less than it costs ARI.",
    "Raise min cluster size until HDBSCAN labels most of the data as noise, then "
    "look at the excluding-noise silhouette. It looks excellent - the method is "
    "being graded only on the tidy remnant it kept.",
]

GLOSSARY = [
    ("Ground truth", "The labels the generator used to create the data. Known here "
                     "only because the data is synthetic."),
    ("Noise (-1)", "A point a density method refused to place in any cluster. Drawn "
                   "as a grey cross. Only OPTICS and HDBSCAN produce these."),
    ("k", "The number of clusters an algorithm is told to find."),
    ("Internal metric", "Scores a labelling from the data's geometry alone, without "
                        "the true labels."),
    ("External metric", "Scores a labelling by comparing it against the true labels."),
    ("NaN", "The metric was undefined for this labelling - usually fewer than two "
            "real clusters were found."),
]
