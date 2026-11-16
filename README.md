# K-means clustering (pure Python)

Lloyd’s k-means on plain lists: assign → mean update → repeat until centroids stop moving.

```text
X (n_samples, n_features)
  → distances to n_clusters centroids
  → labels
  → new centroids = mean(points in each cluster)
```

No NumPy / PyTorch in `src/` — only the Python standard library (plus matplotlib for plots).

## Tutorial

Video walkthrough: [K-means clustering (YouTube)](https://www.youtube.com/watch?v=3RAEwPiZkkw)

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

Writes `dataset/blobs.csv` + `dataset/centers.csv` (synthetic 2D blobs).

## Run clustering

```bash
make run
make run N_CLUSTERS=3 MAX_ITERS=50 SEED=0
# or: python3 src/main.py run --n-clusters 4
```

Writes:

- `output/clusters.png` — points colored by assignment + centroids
- `output/inertia.png` — SSE vs iteration
- `output/result.json` — centroids, labels, history
- `output/metrics.json` — summary stats

## Notebook

```bash
jupyter notebook jupyter-notebook/kmeans.ipynb
```

Interactive walkthrough of data → fit → plots → elbow sweep → one manual iteration.

## Explain

Print the Burmese guide in the terminal:

```bash
make explain
# or: python3 src/main.py explain
```

Guides on disk:

- English: [`explain/en/EXPLAIN.md`](explain/en/EXPLAIN.md)
- 中文: [`explain/cn/EXPLAIN.md`](explain/cn/EXPLAIN.md)
- မြန်မာ: [`explain/mm/EXPLAIN.md`](explain/mm/EXPLAIN.md)

## Clean

```bash
make clean
```

## Layout

| Path | Description |
|------|-------------|
| `src/kmeans.py` | `KMeans` fit / predict on Python lists |
| `src/dataset.py` | blob generation + CSV load/save |
| `src/visualize.py` | cluster + inertia plots |
| `src/main.py` | `data` / `run` CLI |
| `src/config.py` | default paths and hyperparameters |
| `jupyter-notebook/kmeans.ipynb` | interactive demo |
| `explain/{en,cn,mm}/EXPLAIN.md` | how it works |
| `dataset/` | `blobs.csv`, `centers.csv` |
| `output/` | plots and metrics |
