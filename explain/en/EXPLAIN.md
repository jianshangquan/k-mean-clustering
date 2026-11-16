# K-means (pure Python) — full step-by-step explanation

This document walks through **exactly** what this repo does: synthetic blobs → pure-Python Lloyd k-means → plots / metrics.

It is **unsupervised clustering**: there are no class labels used for training. True labels in the dataset exist only so we can *visualize* how well the algorithm recovered the blobs.

[မြန်မာမူ](../mm/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)

---

## 0. Big picture

### Shape names

| Name | Meaning | Default example |
|------|---------|-----------------|
| `n_samples` | how many points (rows) are in the dataset | `600` |
| `n_features` | how many numbers describe each point (columns / dimensions) | `2` |
| `n_clusters` | how many groups the algorithm should find | `4` |

Array shapes:

| Shape | Meaning |
|-------|---------|
| `(n_samples, n_features)` | data matrix `X` — e.g. `(600, 2)` |
| `(n_clusters, n_features)` | centroids — e.g. `(4, 2)` |
| `(n_samples,)` | one label per point — e.g. `(600,)` |
| `(n_samples, n_clusters)` | distance from every point to every centroid — e.g. `(600, 4)` |

| Piece | Role |
|-------|------|
| **Data** | `dataset/blobs.csv` (+ `centers.csv`) — points `X` shaped `(n_samples, n_features)` plus optional true labels |
| **n_clusters** | How many groups we ask the algorithm to find |
| **Centroids** | One mean vector per group, shape `(n_clusters, n_features)` |
| **Assign** | Each point → nearest centroid (squared Euclidean) |
| **Update** | Each centroid → mean of its assigned points |
| **Stop** | Centroids barely move (`tol`) or hit `max_iters` |
| **Inertia** | Total squared error (SSE) — lower is tighter clusters |

```text
dataset/blobs.csv   (or make data)
        │
        ▼  load X (n_samples, n_features)   (src/dataset.py)
        │
        ▼  KMeans.fit                       (src/kmeans.py)
  init n_clusters centroids from random points
        │
        ├─ assign: labels = argmin ||x − centroid||²
        ├─ update: centroid = mean({x : assigned to that cluster})
        └─ repeat until shift < tol
        │
        ▼  plots + metrics                  (src/visualize.py, src/main.py)
  output/clusters.png
  output/inertia.png
  output/result.json
  output/metrics.json
```

**Intuition:** pretend each cluster has a “flag” (centroid) planted in space. Every point joins the nearest flag. Then you move each flag to the middle of its members. Repeat. Flags drift into the dense clouds.

**Why pure Python?** So distances and means are plain loops/lists you can inspect — not a black-box `sklearn.cluster.KMeans`. There is **no** neural net training here; k-means does not use gradients.

---

## 1. What problem is this solving?

You have points in space and want to **partition** them into `n_clusters` groups of similar points.

| Approach | Needs labels? | Output |
|----------|---------------|--------|
| Classification (supervised) | yes | class of each point |
| **K-means (this repo)** | no | cluster id `0…n_clusters−1` + centroids |

Defaults in `src/config.py`:

| Constant | Default | Meaning |
|----------|---------|---------|
| `N_SAMPLES` | 600 | `n_samples` — number of points |
| `N_FEATURES` | 2 | `n_features` — length of each point vector |
| `N_TRUE_CLUSTERS` | 4 | how many blobs we *generate* |
| `N_CLUSTERS` | 4 | `n_clusters` — how many clusters k-means *searches for* |
| `MAX_ITERS` | 100 | iteration cap |
| `TOL` | `1e-4` | stop when max centroid move &lt; this |
| `SEED` | 42 | reproducibility |

`N_TRUE_CLUSTERS` (data) and `N_CLUSTERS` (algorithm) are different knobs. They often match for demos, but you can run `make run N_CLUSTERS=3` on 4-blob data to see mismatch.

---

## 2. The data: how blobs are made

File: `src/dataset.py` → `generate_blobs`.

1. Place `n_clusters` true centers on a circle of radius 4 (nice 2D layout).
2. If `n_features > 2`, pad extra random dimensions onto each center.
3. For each center, sample about `n_samples / n_clusters` points:

```text
point = center + Normal(0, cluster_std²)   # default std = 0.75
```

4. Shuffle all points. Save points+labels to `dataset/blobs.csv` and true centers to `dataset/centers.csv`.

| Name | Shape (long form) | Meaning |
|------|-------------------|---------|
| `X` | `(n_samples, n_features)` | points fed to k-means |
| `y` | `(n_samples,)` | **true** blob id (for plots only) |
| `centers` | `(n_true_clusters, n_features)` | true generating centers |

**`n_features`:** length of each point vector. With `2`, a point is `(x0, x1)` and we can scatter-plot. With `10`, each point has 10 numbers — algorithm still works; plotting uses the first two axes only.

**`n_clusters` (in dataset):** number of planted blobs = ground truth. Not the same variable as `n_clusters` / `N_CLUSTERS` passed to `KMeans(...)`.

---

## 3. Algorithm: Lloyd’s k-means

File: `src/kmeans.py`.

### 3.1 Initialize centroids

```text
pick n_clusters distinct random rows from X
  → centroids shape (n_clusters, n_features)
```

Code: `_init_centroids` uses `random.Random(seed)` so runs are reproducible.

Bad luck on init can matter (local optima). This demo uses random-from-data, not k-means++.

### 3.2 Assign step

For every point `x_i` and every centroid `c[cluster_idx]`:

```text
d²(i, cluster_idx) = Σ over features (x_i[feature] − c[cluster_idx][feature])²
label_i            = argmin over clusters  d²(i, cluster_idx)
```

Nested loops in `_assign_labels` / `_squared_distance`:

```text
for each point          →  (n_samples, 1, n_features)
for each centroid  →  (1, n_clusters, n_features)
difference              →  (n_samples, n_clusters, n_features)
sum over n_features     →  (n_samples, n_clusters)   # squared distances
argmin over n_clusters  →  (n_samples,)              # labels
```

### 3.3 Update step

For each `cluster_idx`:

```text
c[cluster_idx] ← mean of all X[i] where label_i = cluster_idx
```

If a cluster gets **zero** points (empty), this code **keeps** the old centroid so training does not crash.

### 3.4 One full iteration

```text
labels     = assign(X, centroids)
new_c      = update(X, labels)
shift      = max over clusters || new_c[cluster_idx] − centroids[cluster_idx] ||₂
inertia    = Σ_i || X[i] − centroids[label_i] ||²
centroids  = new_c
stop if shift < tol
```

Inertia is recorded each iteration → `output/inertia.png`.

---

## 4. Worked micro-example (2 features, 2 clusters)

Suppose:

```text
X = [(0,0), (0,1), (5,5), (5,6)]
init centroids = (0,0) and (5,5)
```

**Assign**

| Point | Dist² to (0,0) | Dist² to (5,5) | Label |
|-------|----------------|----------------|-------|
| (0,0) | 0 | 50 | 0 |
| (0,1) | 1 | 41 | 0 |
| (5,5) | 50 | 0 | 1 |
| (5,6) | 61 | 1 | 1 |

**Update**

```text
c0 = mean{(0,0),(0,1)} = (0, 0.5)
c1 = mean{(5,5),(5,6)} = (5, 5.5)
```

Next assign usually keeps the same split → shift becomes tiny → stop.

---

## 5. How the CLI ties it together

`src/main.py`:

| Command | What it does |
|---------|----------------|
| `python3 src/main.py data` | generate / save `dataset/blobs.csv` (+ `centers.csv`) |
| `python3 src/main.py run --n-clusters 4` | fit, write plots + `result.json` + `metrics.json` |

`make run` is a thin wrapper around `run`.

After fit, `predict(X_new)` only re-runs the **assign** step with frozen centroids — no further updates.

---

## 6. Reading the outputs

| File | Content |
|------|---------|
| `output/clusters.png` | points colored by predicted label; black `X` = learned centroids; white circles = true centers |
| `output/inertia.png` | SSE vs iteration (should drop then flatten) |
| `output/result.json` | lists: centroids, labels, history, … |
| `output/metrics.json` | `n_clusters`, `n_iters`, final `inertia`, seed |

If inertia falls sharply then plateaus within a few steps (often 3–10 on this toy data), that means the flags already sat inside the clouds.

---

## 7. Choosing n_clusters (elbow idea)

The notebook sweeps `n_clusters = 1…8` and plots inertia.

```text
larger n_clusters  →  inertia can only go down (or stay)
              (more centroids can always fit as well or better)
```

Look for an **elbow**: big gains early, then diminishing returns. For our 4-blob data, the elbow is often near `n_clusters=4`.

Elbow is a heuristic, not a proof of the “true” number of clusters.

---

## 8. What k-means assumes / fails at

| Assumption / limit | Effect |
|--------------------|--------|
| Spherical-ish clusters (uses Euclidean mean) | elongated or ring-shaped groups → poor fit |
| You must pick `n_clusters` | wrong `n_clusters` merges or splits groups |
| Sensitive to init | different seeds → different local optima |
| Equal-ish cluster variance | one huge blob can “steal” a centroid |
| Not a neural network | no `loss.backward()`; iterative geometry only |

---

## 9. Map: idea → code

| Idea | Code |
|------|------|
| Defaults | `src/config.py` |
| Build / load `X` | `src/dataset.py` |
| Init / assign / update / stop | `src/kmeans.py` (`KMeans.fit`) |
| Scatter + inertia curves | `src/visualize.py` |
| CLI | `src/main.py` |
| Interactive walkthrough | `jupyter-notebook/kmeans.ipynb` |

---

## 10. Run it yourself

```bash
make install
make data
make run
# or open jupyter-notebook/kmeans.ipynb
```

Then open `output/clusters.png` and compare black `X` markers to the white true centers — on this dataset they should nearly coincide when `n_clusters=4`.
