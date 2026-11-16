"""Draw charts with matplotlib. Inputs are plain JS-like arrays."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_clusters(
    points: list[list[float]],
    labels: list[int],
    centroids: list[list[float]],
    path: Path,
    title: str = "K-means clusters",
    true_centers: list[list[float]] | None = None,
) -> None:
    """Scatter plot of points colored by cluster id.

    JS mental model:
      xs = points.map(p => p[0])
      ys = points.map(p => p[1])
      plot.scatter(xs, ys, { color: labels })
    """
    xs: list[float] = []
    ys: list[float] = []
    for point in points:
        xs.append(point[0])
        ys.append(point[1])

    centroid_xs: list[float] = []
    centroid_ys: list[float] = []
    for centroid in centroids:
        centroid_xs.append(centroid[0])
        centroid_ys.append(centroid[1])

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        xs,
        ys,
        c=labels,
        cmap="tab10",
        s=18,
        alpha=0.75,
        linewidths=0,
    )
    ax.scatter(
        centroid_xs,
        centroid_ys,
        c="black",
        marker="X",
        s=160,
        linewidths=1.5,
        label="centroids",
        zorder=5,
    )

    if true_centers is not None:
        true_xs: list[float] = []
        true_ys: list[float] = []
        for center in true_centers:
            true_xs.append(center[0])
            true_ys.append(center[1])
        ax.scatter(
            true_xs,
            true_ys,
            c="white",
            edgecolors="black",
            marker="o",
            s=80,
            label="true centers",
            zorder=4,
        )

    ax.set_title(title)
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")
    ax.legend(loc="best")
    fig.colorbar(scatter, ax=ax, label="cluster")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_inertia(history: list[float], path: Path) -> None:
    """Line chart of SSE vs iteration (should go down then flatten)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    iterations = list(range(1, len(history) + 1))
    ax.plot(iterations, history, marker="o", linewidth=1.5)
    ax.set_title("Inertia over iterations")
    ax.set_xlabel("iteration")
    ax.set_ylabel("inertia (SSE)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
