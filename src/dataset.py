"""Generate and load 2D blob datasets for k-means demos.

synthetic Gaussian blob များ ထုတ် → CSV သိမ်း / ဖတ်။
true labels သည် k-means လေ့ကျင့်ရန် မဟုတ် — ပုံဆွဲ နှိုင်းယှဉ်ရန်သာ။
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gaussian blob များ ထုတ်ပြီး (X, true_labels, true_centers) ပြန်ပေးသည်။

    ပုံသဏ္ဍာန် —
      X:       (n_samples, n_features)
      labels:  (n_samples,)
      centers: (n_clusters, n_features)
    """
    g = torch.Generator().manual_seed(seed)

    # true centers ကို စက်ဝိုင်းပေါ်တွင် ညီညီခွဲထား (2D အတွက် သင့်တော်)
    angles = torch.linspace(0, 2 * torch.pi, n_clusters + 1)[:-1]
    radius = 4.0
    centers = torch.stack([
        radius * torch.cos(angles), 
        radius * torch.sin(angles)
    ], dim=1)
    # n_features > 2 ဆိုလျှင် အပို dimension များကို ကျပန်း pad
    if n_features > 2:
        pad = torch.randn(n_clusters, n_features - 2, generator=g) * 0.5
        centers = torch.cat([centers, pad], dim=1)
    centers = centers[:, :n_features]

    # အမှတ်များကို cluster တိုင်းသို့ မျှတစွာ ခွဲဝေ
    counts = [n_samples // n_clusters] * n_clusters
    for i in range(n_samples % n_clusters):
        counts[i] += 1

    chunks: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for cluster_idx, count in enumerate[int](counts):
        # point = center + Normal(0, cluster_std²)
        noise = torch.randn(count, n_features, generator=g) * cluster_std
        chunks.append(centers[cluster_idx] + noise)
        labels.append(torch.full((count,), cluster_idx, dtype=torch.long))

    X = torch.cat(chunks, dim=0)
    y = torch.cat(labels, dim=0)

    # အတန်းအစီအစဉ် ရောမွှေ (cluster တုံးမဖြစ်စေရန်)
    perm = torch.randperm(n_samples, generator=g)
    return X[perm], y[perm], centers


def _feature_header(n_features: int, *, with_label: bool) -> str:
    """CSV header — x0,x1,... (+ label optional)။"""
    cols = [f"x{i}" for i in range(n_features)]
    if with_label:
        cols.append("label")
    return ",".join(cols)


def save_dataset(
    X: torch.Tensor,
    y: torch.Tensor,
    centers: torch.Tensor,
    path: Path | None = None,
) -> Path:
    """အမှတ်+label → blobs.csv၊ true centers → centers.csv။"""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DATASET_DIR / BLOBS_CSV)
    centers_path = path.with_name(CENTERS_CSV)

    n_features = X.shape[1]
    blobs = np.column_stack([X.numpy(), y.numpy()])
    np.savetxt(
        path,
        blobs,
        delimiter=",",
        header=_feature_header(n_features, with_label=True),
        comments="",
        fmt=["%.6f"] * n_features + ["%d"],
    )
    np.savetxt(
        centers_path,
        centers.numpy(),
        delimiter=",",
        header=_feature_header(n_features, with_label=False),
        comments="",
        fmt="%.6f",
    )
    return path


def load_dataset(path: Path | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CSV နှစ်ဖိုင်မှ (X, y, centers) ပြန်ဖတ်သည်။"""
    path = path or (DATASET_DIR / BLOBS_CSV)
    centers_path = path.with_name(CENTERS_CSV)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run `make data` first.")
    if not centers_path.exists():
        raise FileNotFoundError(f"Centers not found: {centers_path}. Run `make data` first.")

    blobs = np.loadtxt(path, delimiter=",", skiprows=1)
    centers = np.loadtxt(centers_path, delimiter=",", skiprows=1)
    # အတန်းတစ်ကြောင်းသာ ရှိလျှင် 1D → 2D
    if blobs.ndim == 1:
        blobs = blobs.reshape(1, -1)
    if centers.ndim == 1:
        centers = centers.reshape(1, -1)

    X = torch.from_numpy(blobs[:, :-1]).float()  # feature ကော်လံများ
    y = torch.from_numpy(blobs[:, -1]).long()  # နောက်ဆုံးကော်လံ = label
    centers_t = torch.from_numpy(centers).float()
    return X, y, centers_t


def ensure_dataset(force: bool = False, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CSV ရှိပြီး force မဟုတ် → ဖတ်; မဟုတ်ရင် ထုတ်ပြီး သိမ်း။"""
    path = DATASET_DIR / BLOBS_CSV
    centers_path = DATASET_DIR / CENTERS_CSV
    if path.exists() and centers_path.exists() and not force:
        return load_dataset(path)
    X, y, centers = generate_blobs(**kwargs)
    save_dataset(X, y, centers, path)
    return X, y, centers
