"""Plot clusters and inertia curve."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch


def plot_clusters(
    X: torch.Tensor,
    labels: torch.Tensor,
    centroids: torch.Tensor,
    path: Path,
    title: str = "K-means clusters",
    true_centers: torch.Tensor | None = None,
) -> None:
    X_np = X[:, :2].detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    centroids_np = centroids[:, :2].detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        X_np[:, 0],
        X_np[:, 1],
        c=labels_np,
        cmap="tab10",
        s=18,
        alpha=0.75,
        linewidths=0,
    )
    ax.scatter(
        centroids_np[:, 0],
        centroids_np[:, 1],
        c="black",
        marker="X",
        s=160,
        linewidths=1.5,
        label="centroids",
        zorder=5,
    )
    if true_centers is not None:
        tc = true_centers[:, :2].detach().cpu().numpy()
        ax.scatter(
            tc[:, 0],
            tc[:, 1],
            c="white",
            edgecolors="black",
            marker="o",
            s=80,
            label="true centers",
            zorder=4,
        )
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend(loc="best")
    fig.colorbar(scatter, ax=ax, label="cluster")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_inertia(history: list[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(history) + 1), history, marker="o", linewidth=1.5)
    ax.set_title("Inertia over iterations")
    ax.set_xlabel("iteration")
    ax.set_ylabel("inertia (SSE)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
