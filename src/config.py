from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "output"

# Synthetic blob defaults
N_SAMPLES = 600
N_FEATURES = 2
N_TRUE_CLUSTERS = 4
CLUSTER_STD = 0.75
SEED = 42

# K-means defaults
N_CLUSTERS = 4
MAX_ITERS = 100
TOL = 1e-4
