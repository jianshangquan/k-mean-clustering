"""Project defaults — like a JS `config.js` / `constants.js` file."""

from pathlib import Path

# __file__ = this file's path (like import.meta.url in JS)
# parents[1] = go up from src/ -> project root
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"  # folder for blobs.csv + centers.csv
OUTPUT_DIR = ROOT / "output"  # folder for plots + result.json

# --- Fake dataset defaults (used by dataset.py) ---
N_SAMPLES = 600  # how many points (like array.length)
N_FEATURES = 2  # numbers per point: [x0, x1]  (2D chart)
N_TRUE_CLUSTERS = 4  # how many real blobs we plant when generating data
CLUSTER_STD = 0.75  # noise size around each center (bigger = fluffier cloud)
SEED = 42  # random seed so results are repeatable

# --- K-means defaults (used by kmeans.py / main.py) ---
N_CLUSTERS = 4  # how many groups the algorithm should find
MAX_ITERS = 100  # stop after this many loops even if not converged
TOL = 1e-4  # stop when centroids move less than this (tolerance)
