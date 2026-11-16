"""CLI for generating data and running PyTorch k-means."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from config import MAX_ITERS, N_CLUSTERS, OUTPUT_DIR, SEED, TOL
from dataset import ensure_dataset
from kmeans import KMeans
from visualize import plot_clusters, plot_inertia


def cmd_data(args: argparse.Namespace) -> None:
    X, y, centers = ensure_dataset(force=args.force, seed=args.seed)
    path = Path(__file__).resolve().parents[1] / "dataset" / "blobs.csv"
    print(f"Saved {X.shape[0]} points → {path}")
    print(f"  features={X.shape[1]}  true_clusters={int(y.max()) + 1}")
    print(f"  true centers:\n{centers}")


def cmd_run(args: argparse.Namespace) -> None:
    X, y_true, true_centers = ensure_dataset(force=False, seed=args.seed)
    model = KMeans(
        n_clusters=args.n_clusters,
        max_iters=args.max_iters,
        tol=args.tol,
        seed=args.seed,
    )
    labels = model.fit_predict(X)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clusters_path = OUTPUT_DIR / "clusters.png"
    inertia_path = OUTPUT_DIR / "inertia.png"
    result_path = OUTPUT_DIR / "result.pt"
    metrics_path = OUTPUT_DIR / "metrics.json"

    plot_clusters(
        X,
        labels,
        model.centroids,
        clusters_path,
        title=f"K-means (n_clusters={args.n_clusters}, iters={model.n_iters_})",
        true_centers=true_centers if X.shape[1] >= 2 else None,
    )
    plot_inertia(model.history_, inertia_path)

    torch.save(
        {
            "centroids": model.centroids,
            "labels": labels,
            "inertia": model.inertia_,
            "history": model.history_,
            "n_iters": model.n_iters_,
            "y_true": y_true,
        },
        result_path,
    )

    metrics = {
        "n_clusters": args.n_clusters,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_iters": model.n_iters_,
        "inertia": model.inertia_,
        "tol": args.tol,
        "seed": args.seed,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"Converged in {model.n_iters_} iterations")
    print(f"Inertia (SSE): {model.inertia_:.4f}")
    print(f"Centroids:\n{model.centroids}")
    print(f"Wrote {clusters_path}")
    print(f"Wrote {inertia_path}")
    print(f"Wrote {result_path}")
    print(f"Wrote {metrics_path}")


def build_cmd_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PyTorch k-means clustering experiment")
    sub = p.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="Generate synthetic blob dataset")
    data.add_argument("--force", action="store_true", help="Regenerate even if blobs.csv exists")
    data.add_argument("--seed", type=int, default=SEED)
    data.set_defaults(func=cmd_data)

    run = sub.add_parser("run", help="Fit k-means and write plots/metrics")
    run.add_argument("--n-clusters", type=int, default=N_CLUSTERS)
    run.add_argument("--max-iters", type=int, default=MAX_ITERS)
    run.add_argument("--tol", type=float, default=TOL)
    run.add_argument("--seed", type=int, default=SEED)
    run.set_defaults(func=cmd_run)

    return p


def main() -> None:
    parser = build_cmd_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
