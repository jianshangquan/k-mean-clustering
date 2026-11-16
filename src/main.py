"""CLI entry point — command-line မှ ခေါ်သည့် အဓိက ဖိုင်။

subcommand များ —
  data     → synthetic blob ဒေတာ ထုတ် / သိမ်း
  run      → k-means fit လုပ်ပြီး ပုံ + metrics ရေး
  explain  → မြန်မာ ရှင်းလင်းချက်ကို terminal တွင် ပြ
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import MAX_ITERS, N_CLUSTERS, OUTPUT_DIR, ROOT, SEED, TOL
from dataset import ensure_dataset
from kmeans import KMeans
from visualize import plot_clusters, plot_inertia

# မြန်မာ ရှင်းလင်းချက် ဖိုင်
EXPLAIN_MM = ROOT / "explain" / "mm" / "EXPLAIN.md"


def cmd_data(args: argparse.Namespace) -> None:
    """`data` command — blob dataset ထုတ်ပြီး CSV သိမ်းသည်။"""
    points, labels, centers = ensure_dataset(force=args.force, seed=args.seed)
    path = Path(__file__).resolve().parents[1] / "dataset" / "blobs.csv"

    print(f"Saved {len(points)} points → {path}")
    print(f"  features={len(points[0])}  true_clusters={max(labels) + 1}")
    print("  true centers:")
    for center in centers:
        print(f"    {center}")


def cmd_run(args: argparse.Namespace) -> None:
    """`run` command — k-means fit လုပ်ပြီး output/ သို့ ရလဒ်ရေးသည်။"""
    # ensure_dataset ပြန်ပေးသော အမည်များနှင့် တူအောင် unpack
    # labels = စစ်မှန် blob id (ပုံအတွက်); predicted_labels = algorithm ရလဒ်
    points, labels, centers = ensure_dataset(force=False, seed=args.seed)

    model = KMeans(
        n_clusters=args.n_clusters,
        max_iterations=args.max_iters,
        tolerance=args.tol,
        seed=args.seed,
    )
    predicted_labels = model.fit_predict(points)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clusters_path = OUTPUT_DIR / "clusters.png"
    inertia_path = OUTPUT_DIR / "inertia.png"
    result_path = OUTPUT_DIR / "result.json"
    metrics_path = OUTPUT_DIR / "metrics.json"

    # cluster ပုံ — အမှတ်များကို predicted label အလိုက် အရောင်ခြယ်
    plot_clusters(
        points,
        predicted_labels,
        model.centroids or [],
        clusters_path,
        title=f"K-means (n_clusters={args.n_clusters}, iters={model.n_iterations_})",
        true_centers=centers if len(points[0]) >= 2 else None,
    )
    # inertia (SSE) vs iteration မျဉ်းကွေး
    plot_inertia(model.history_, inertia_path)

    # ရလဒ်အပြည့်အစုံကို JSON အဖြစ် သိမ်း
    result = {
        "centroids": model.centroids,
        "predicted_labels": predicted_labels,
        "labels": labels,
        "inertia": model.inertia_,
        "history": model.history_,
        "n_iterations": model.n_iterations_,
        "centers": centers,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")

    # အကျဉ်းချုပ် ကိန်းဂဏန်းများ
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
    """`explain` command — မြန်မာ EXPLAIN.md ကို print လုပ်သည်။"""
    if not EXPLAIN_MM.exists():
        raise FileNotFoundError(f"Explain guide not found: {EXPLAIN_MM}")
    print(EXPLAIN_MM.read_text(encoding="utf-8"), end="")


def build_cmd_parser() -> argparse.ArgumentParser:
    """argparse subcommands တည်ဆောက်သည်။

    set_defaults(func=...) ဖြင့် subcommand တိုင်းကို handler ချိတ်သည်။
    ဥပမာ — `data` ရွေးလျှင် args.func = cmd_data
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

    explain_parser = subparsers.add_parser("explain", help="မြန်မာဘာသာဖြင့် k-means ရှင်းလင်းချက် ပြရန်")
    explain_parser.set_defaults(func=cmd_explain)

    return parser


def main() -> None:
    # ၁) parser တည်ဆောက်  ၂) argv ဖတ်  ၃) ရွေးထားသော handler ကို ခေါ်
    parser = build_cmd_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
