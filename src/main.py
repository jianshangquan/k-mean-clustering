"""CLI entry point — like a Node.js `bin` / `cli.js` script.

Commands:
  data     -> generate CSV dataset
  run      -> fit k-means + write plots/metrics
  explain  -> print Burmese guide to the terminal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import MAX_ITERS, N_CLUSTERS, OUTPUT_DIR, ROOT, SEED, TOL
from dataset import ensure_dataset
from kmeans import KMeans
from visualize import plot_clusters, plot_inertia

EXPLAIN_MM = ROOT / "explain" / "mm" / "EXPLAIN.md"


def cmd_data(args: argparse.Namespace) -> None:
    """Handle: python main.py data [--force] [--seed 42]"""
    points, labels, centers = ensure_dataset(force=args.force, seed=args.seed)
    path = Path(__file__).resolve().parents[1] / "dataset" / "blobs.csv"

    print(f"Saved {len(points)} points → {path}")
    print(f"  features={len(points[0])}  true_clusters={max(labels) + 1}")
    print("  true centers:")
    for center in centers:
        print(f"    {center}")


def cmd_run(args: argparse.Namespace) -> None:
    """Handle: python main.py run [--n-clusters 4] ..."""
    points, y_true, true_centers = ensure_dataset(force=False, seed=args.seed)

    # like: const model = new KMeans({ nClusters, maxIterations, tolerance, seed })
    model = KMeans(
        n_clusters=args.n_clusters,
        max_iterations=args.max_iters,
        tolerance=args.tol,
        seed=args.seed,
    )
    labels = model.fit_predict(points)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clusters_path = OUTPUT_DIR / "clusters.png"
    inertia_path = OUTPUT_DIR / "inertia.png"
    result_path = OUTPUT_DIR / "result.json"
    metrics_path = OUTPUT_DIR / "metrics.json"

    plot_clusters(
        points,
        labels,
        model.centroids or [],
        clusters_path,
        title=f"K-means (n_clusters={args.n_clusters}, iters={model.n_iterations_})",
        true_centers=true_centers if len(points[0]) >= 2 else None,
    )
    plot_inertia(model.history_, inertia_path)

    # save full result — like fs.writeFileSync('result.json', JSON.stringify(...))
    result = {
        "centroids": model.centroids,
        "labels": labels,
        "inertia": model.inertia_,
        "history": model.history_,
        "n_iterations": model.n_iterations_,
        "y_true": y_true,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")

    metrics = {
        "n_clusters": args.n_clusters,
        "n_samples": len(points),
        "n_features": len(points[0]),
        "n_iterations": model.n_iterations_,
        "inertia": model.inertia_,
        "tolerance": args.tol,
        "seed": args.seed,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"Converged in {model.n_iterations_} iterations")
    print(f"Inertia (SSE): {model.inertia_:.4f}")
    print("Centroids:")
    for centroid in model.centroids or []:
        print(f"  {centroid}")
    print(f"Wrote {clusters_path}")
    print(f"Wrote {inertia_path}")
    print(f"Wrote {result_path}")
    print(f"Wrote {metrics_path}")


def cmd_explain(_args: argparse.Namespace) -> None:
    """Handle: python main.py explain  (prints Burmese markdown)."""
    if not EXPLAIN_MM.exists():
        raise FileNotFoundError(f"Explain guide not found: {EXPLAIN_MM}")
    print(EXPLAIN_MM.read_text(encoding="utf-8"), end="")


def build_cmd_parser() -> argparse.ArgumentParser:
    """Build CLI parser.

    JS analogy (commander / yargs):
      program
        .command('data')
        .command('run')
        .command('explain')

    set_defaults(func=...) stores the handler on args, then we call args.func(args).
    """
    parser = argparse.ArgumentParser(description="Pure-Python k-means clustering experiment")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data", help="Generate synthetic blob dataset")
    data_parser.add_argument("--force", action="store_true", help="Regenerate even if blobs.csv exists")
    data_parser.add_argument("--seed", type=int, default=SEED)
    data_parser.set_defaults(func=cmd_data)

    run_parser = subparsers.add_parser("run", help="Fit k-means and write plots/metrics")
    run_parser.add_argument("--n-clusters", type=int, default=N_CLUSTERS)
    run_parser.add_argument("--max-iters", type=int, default=MAX_ITERS)
    run_parser.add_argument("--tol", type=float, default=TOL)
    run_parser.add_argument("--seed", type=int, default=SEED)
    run_parser.set_defaults(func=cmd_run)

    explain_parser = subparsers.add_parser("explain", help="Print Burmese k-means explanation")
    explain_parser.set_defaults(func=cmd_explain)

    return parser


def main() -> None:
    # 1) build parser  2) parse argv  3) call selected handler
    # JS: const args = program.parse(); args.handler(args)
    parser = build_cmd_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    # like: if (require.main === module) main()
    main()
