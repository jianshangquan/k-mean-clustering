"""Synthetic blob ဒေတာ ထုတ် / CSV သိမ်း / ဖတ်။

အမှတ်ပုံစံ —
  point  = [x0, x1]                 # ဥပမာ 2D
  points = [[0.1, 2.3], ...]

true labels သည် k-means လေ့ကျင့်ရန် မဟုတ် — ပုံဆွဲ နှိုင်းယှဉ်ရန်သာ။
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

BLOBS_CSV = "blobs.csv"  # အမှတ်များ + label
CENTERS_CSV = "centers.csv"  # စစ်မှန် generating centers


def generate_blobs(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    n_clusters: int = N_TRUE_CLUSTERS,
    cluster_std: float = CLUSTER_STD,
    seed: int = SEED,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """Gaussian blob များ ထုတ်ပြီး (points, labels, centers) ပြန်ပေးသည်။

    ပြန်ပေး —
      points  — အမှတ်များ (အရှည် = n_samples)
      labels  — စစ်မှန် blob id (ပုံအတွက်သာ)
      centers — စစ်မှန် generating centers (အရှည် = n_clusters)
    """
    rng = random.Random(seed)

    # true centers ကို စက်ဝိုင်းပေါ်တွင် ညီညီခွဲထား (2D အတွက် သင့်တော်)
    centers: list[list[float]] = []
    radius = 4.0
    for i in range(n_clusters):
        angle = 2 * math.pi * i / n_clusters
        center = [radius * math.cos(angle), radius * math.sin(angle)]

        # n_features > 2 ဆိုလျှင် အပို dimension များကို ကျပန်း pad
        if n_features > 2:
            for _ in range(n_features - 2):
                center.append(rng.gauss(0.0, 0.5))

        centers.append(center[:n_features])

    # အမှတ်များကို cluster တိုင်းသို့ မျှတစွာ ခွဲဝေ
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
            labels.append(cluster_idx)  # ဤအမှတ်၏ စစ်မှန် blob id

    # အတန်းအစီအစဉ် ရောမွှေ (cluster တုံးမဖြစ်စေရန်)
    order = list(range(n_samples))
    rng.shuffle(order)

    shuffled_points: list[list[float]] = []
    shuffled_labels: list[int] = []
    for i in order:
        shuffled_points.append(points[i])
        shuffled_labels.append(labels[i])

    return shuffled_points, shuffled_labels, centers


def _feature_header(n_features: int, with_label: bool) -> list[str]:
    """CSV header — x0,x1,... (+ label optional)။"""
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
    """အမှတ်+label → blobs.csv၊ true centers → centers.csv။"""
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
    """CSV နှစ်ဖိုင်မှ (points, labels, centers) ပြန်ဖတ်သည်။"""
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
    for row in rows[1:]:  # header ကျော်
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
    """CSV ရှိပြီး force=False → ဖတ်; မဟုတ်ရင် ထုတ်ပြီး သိမ်း။

    လုပ်ပုံ —
      ဖိုင်ရှိပြီး force မဟုတ် → load_dataset()
      မဟုတ်ရင် generate_blobs() → save_dataset() → ပြန်ပေး
    """
    path = DATASET_DIR / BLOBS_CSV
    centers_path = DATASET_DIR / CENTERS_CSV

    if path.exists() and centers_path.exists() and not force:
        return load_dataset(path)

    points, labels, centers = generate_blobs(**kwargs)
    save_dataset(points, labels, centers, path)
    return points, labels, centers
