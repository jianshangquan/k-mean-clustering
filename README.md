# K-means clustering (PyTorch)

Lloyd’s k-means on tensors: assign → mean update → repeat until centroids stop moving.

```text
X (N, D)  →  dists to K centroids  →  labels  →  new centroids = mean(points in cluster)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Generate data

```bash
make data
# or: python3 src/main.py data --force
```

Writes `dataset/blobs.pt` (synthetic 2D blobs).

## Run clustering

```bash
make run
make run K=3 MAX_ITERS=50 SEED=0
# or: python3 src/main.py run --k 4
```

Writes:

- `output/clusters.png` — points colored by assignment + centroids
- `output/inertia.png` — SSE vs iteration
- `output/result.pt` — centroids, labels, history
- `output/metrics.json` — summary stats

## Notebook

```bash
jupyter notebook jupyter-notebook/kmeans.ipynb
```

Interactive walkthrough of data → fit → plots → elbow sweep → one manual iteration.

## Clean

```bash
make clean
```

## Layout

| Path | Description |
|------|-------------|
| `src/kmeans.py` | `KMeans` fit / predict on tensors |
| `src/dataset.py` | blob generation + load/save |
| `src/visualize.py` | cluster + inertia plots |
| `src/main.py` | `data` / `run` CLI |
| `src/config.py` | default paths and hyperparameters |
| `jupyter-notebook/kmeans.ipynb` | interactive demo |
| `dataset/` | `blobs.pt` |
| `output/` | plots and metrics |
