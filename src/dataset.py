"""Create / load synthetic blob data as plain JS-like arrays.

Point shape (JS):
  type Point = number[];          // e.g. [x0, x1]
  type Points = Point[];          // e.g. [[0.1, 2.3], ...]

We save CSV so you can open it in Excel / Numbers too.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from config import (
    CLUSTER_STD,
    DATASET_DIR,
    N_FEATURES,
    N_SAMPLES,
    N_TRUE_CLUSTERS,
    SEED,
)

BLOBS_CSV = "blobs.csv"  # points + label
CENTERS_CSV = "centers.csv"  # true generating centers


def generate_blobs(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    n_clusters: int = N_TRUE_CLUSTERS,
    cluster_std: float = CLUSTER_STD,
    seed: int = SEED,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """Make Gaussian blobs and return (points, trueLabels, trueCenters).

    JS return shape:
      {
        points: number[][],   // length = n_samples
        labels: number[],     // true blob id (for plotting only)
        centers: number[][],  // length = n_clusters
      }
    """
    rng = random.Random(seed)

    # place centers evenly on a circle (nice 2D layout)
    # JS: for (let i = 0; i < nClusters; i++) angle = 2*Math.PI*i/nClusters
    centers: list[list[float]] = []
    radius = 4.0
    for i in range(n_clusters):
        angle = 2 * math.pi * i / n_clusters
        center = [radius * math.cos(angle), radius * math.sin(angle)]

        # if more than 2 features, pad with small random noise dims
        if n_features > 2:
            for _ in range(n_features - 2):
                center.append(rng.gauss(0.0, 0.5))

        centers.append(center[:n_features])

    # split samples across clusters as evenly as possible
    # JS: const base = Math.floor(nSamples / nClusters)
    counts = [n_samples // n_clusters] * n_clusters
    leftover = n_samples % n_clusters
    for i in range(leftover):
        counts[i] += 1

    points: list[list[float]] = []
    labels: list[int] = []

    for cluster_idx in range(n_clusters):
        count = counts[cluster_idx]
        for _ in range(count):
            # point = center + Normal(0, cluster_std)
            point: list[float] = []
            for feature_idx in range(n_features):
                noise = rng.gauss(0.0, cluster_std)
                point.append(centers[cluster_idx][feature_idx] + noise)
            points.append(point)
            labels.append(cluster_idx)

    # shuffle so clusters are not contiguous in the array
    # JS: shuffle indices, then remap
    order = list(range(n_samples))
    rng.shuffle(order)

    shuffled_points: list[list[float]] = []
    shuffled_labels: list[int] = []
    for i in order:
        shuffled_points.append(points[i])
        shuffled_labels.append(labels[i])

    return shuffled_points, shuffled_labels, centers


def _feature_header(n_features: int, with_label: bool) -> list[str]:
    # JS: Array.from({length: nFeatures}, (_, i) => `x${i}`)
    cols: list[str] = []
    for i in range(n_features):
        cols.append(f"x{i}")
    if with_label:
        cols.append("label")
    return cols


def save_dataset(
    points: list[list[float]],
    labels: list[int],
    centers: list[list[float]],
    path: Path | None = None,
) -> Path:
    """Write points+labels to blobs.csv and centers to centers.csv."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DATASET_DIR / BLOBS_CSV)
    centers_path = path.with_name(CENTERS_CSV)

    n_features = len(points[0])

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_feature_header(n_features, with_label=True))
        for i in range(len(points)):
            row: list[str | int] = []
            for value in points[i]:
                row.append(f"{value:.6f}")
            row.append(labels[i])
            writer.writerow(row)

    with centers_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_feature_header(n_features, with_label=False))
        for center in centers:
            row = [f"{value:.6f}" for value in center]
            writer.writerow(row)

    return path


def load_dataset(
    path: Path | None = None,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """Read CSV files back into arrays (like JSON.parse, but for CSV)."""
    path = path or (DATASET_DIR / BLOBS_CSV)
    centers_path = path.with_name(CENTERS_CSV)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run `make data` first.")
    if not centers_path.exists():
        raise FileNotFoundError(f"Centers not found: {centers_path}. Run `make data` first.")

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    if len(rows) < 2:
        raise ValueError(f"Dataset is empty: {path}")

    points: list[list[float]] = []
    labels: list[int] = []
    for row in rows[1:]:  # skip header
        point: list[float] = []
        for value in row[:-1]:
            point.append(float(value))
        points.append(point)
        labels.append(int(float(row[-1])))

    with centers_path.open(encoding="utf-8", newline="") as file:
        center_rows = list(csv.reader(file))
    if len(center_rows) < 2:
        raise ValueError(f"Centers file is empty: {centers_path}")

    centers: list[list[float]] = []
    for row in center_rows[1:]:
        center: list[float] = []
        for value in row:
            center.append(float(value))
        centers.append(center)

    return points, labels, centers


def ensure_dataset(
    force: bool = False,
    **kwargs,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """If CSV exists and force=false -> load; else generate + save.

    JS idea:
      if (fs.existsSync(path) && !force) return load();
      const data = generate();
      save(data);
      return data;
    """
    path = DATASET_DIR / BLOBS_CSV
    centers_path = DATASET_DIR / CENTERS_CSV

    if path.exists() and centers_path.exists() and not force:
        return load_dataset(path)

    points, labels, centers = generate_blobs(**kwargs)
    save_dataset(points, labels, centers, path)
    return points, labels, centers
