"""Generate and load 2D blob datasets for k-means demos."""

from __future__ import annotations

from pathlib import Path

import torch

from config import (
    CLUSTER_STD,
    DATASET_DIR,
    N_FEATURES,
    N_SAMPLES,
    N_TRUE_CLUSTERS,
    SEED,
)


def generate_blobs(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    n_clusters: int = N_TRUE_CLUSTERS,
    cluster_std: float = CLUSTER_STD,
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (X, true_labels, true_centers)."""
    g = torch.Generator().manual_seed(seed)

    # Spread true centers in a rough circle
    angles = torch.linspace(0, 2 * torch.pi, n_clusters + 1)[:-1]
    radius = 4.0
    centers = torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=1)
    if n_features > 2:
        pad = torch.randn(n_clusters, n_features - 2, generator=g) * 0.5
        centers = torch.cat([centers, pad], dim=1)
    centers = centers[:, :n_features]

    counts = [n_samples // n_clusters] * n_clusters
    for i in range(n_samples % n_clusters):
        counts[i] += 1

    chunks: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for k, count in enumerate(counts):
        noise = torch.randn(count, n_features, generator=g) * cluster_std
        chunks.append(centers[k] + noise)
        labels.append(torch.full((count,), k, dtype=torch.long))

    X = torch.cat(chunks, dim=0)
    y = torch.cat(labels, dim=0)

    perm = torch.randperm(n_samples, generator=g)
    return X[perm], y[perm], centers


def save_dataset(
    X: torch.Tensor,
    y: torch.Tensor,
    centers: torch.Tensor,
    path: Path | None = None,
) -> Path:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DATASET_DIR / "blobs.pt")
    torch.save({"X": X, "y": y, "centers": centers}, path)
    return path


def load_dataset(path: Path | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    path = path or (DATASET_DIR / "blobs.pt")
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run `make data` first.")
    payload = torch.load(path, weights_only=True)
    return payload["X"], payload["y"], payload["centers"]


def ensure_dataset(
    force: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    path = DATASET_DIR / "blobs.pt"
    if path.exists() and not force:
        return load_dataset(path)
    X, y, centers = generate_blobs(**kwargs)
    save_dataset(X, y, centers, path)
    return X, y, centers
