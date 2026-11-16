"""CLI for generating data and running PyTorch k-means.

ဤဖိုင်သည် command-line entry point ဖြစ်သည်။
subcommand သုံးခု —
  data     → synthetic blob ဒေတာ ထုတ် / သိမ်း
  run      → k-means fit လုပ်ပြီး ပုံ + metrics ရေး
  explain  → မြန်မာဘာသာ ရှင်းလင်းချက် (EXPLAIN.md) ကို terminal တွင် ပြ
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from config import MAX_ITERS, N_CLUSTERS, OUTPUT_DIR, ROOT, SEED, TOL
from dataset import ensure_dataset
from kmeans import KMeans
from visualize import plot_clusters, plot_inertia

# မြန်မာ ရှင်းလင်းချက် ဖိုင်လမ်းကြောင်း
EXPLAIN_MM = ROOT / "explain" / "mm" / "EXPLAIN.md"


def cmd_data(args: argparse.Namespace) -> None:
    """`data` subcommand — blob dataset ထုတ်ပြီး CSV သိမ်းသည်။"""
    # force=True ဆိုလျှင် ရှိပြီးသား CSV ကို ပြန်ထုတ်မည်
    X, y, centers = ensure_dataset(force=args.force, seed=args.seed)
    path = Path(__file__).resolve().parents[1] / "dataset" / "blobs.csv"
    print(f"Saved {X.shape[0]} points → {path}")
    print(f"  features={X.shape[1]}  true_clusters={int(y.max()) + 1}")
    print(f"  true centers:\n{centers}")


def cmd_run(args: argparse.Namespace) -> None:
    """`run` subcommand — k-means fit လုပ်ပြီး output/ သို့ ရလဒ်ရေးသည်။"""
    # ဒေတာ ဖတ် (မရှိသေးရင် ထုတ်ပေးမည်); y_true / true_centers သည် ပုံဆွဲရန်သာ
    X, y_true, true_centers = ensure_dataset(force=False, seed=args.seed)

    # n_clusters = ရှာမည့် အုပ်စုအရေအတွက်; tolerance = centroid ရွေ့လျားမှု ရပ်တန့်စံ
    model = KMeans(
        n_clusters=args.n_clusters,
        max_iterations=args.max_iters,
        tolerance=args.tol,
        seed=args.seed,
    )
    # fit + predict — အမှတ်တိုင်းကို အနီးဆုံး centroid သို့ သတ်မှတ်
    labels = model.fit_predict(X)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clusters_path = OUTPUT_DIR / "clusters.png"
    inertia_path = OUTPUT_DIR / "inertia.png"
    result_path = OUTPUT_DIR / "result.pt"
    metrics_path = OUTPUT_DIR / "metrics.json"

    # cluster ပုံ — အမှတ်များကို label အလိုက် အရောင်ခြယ်; centroid = အမည်း X
    plot_clusters(
        X,
        labels,
        model.centroids,
        clusters_path,
        title=f"K-means (n_clusters={args.n_clusters}, iters={model.n_iterations_})",
        true_centers=true_centers if X.shape[1] >= 2 else None,
    )
    # inertia (SSE) သည် iteration တိုင်း ကျသင့်သည်
    plot_inertia(model.history_, inertia_path)

    # tensor ရလဒ်များကို .pt ဖိုင်အဖြစ် သိမ်း (နောက်မှ ပြန်ဖတ်ရန်)
    torch.save(
        {
            "centroids": model.centroids,
            "labels": labels,
            "inertia": model.inertia_,
            "history": model.history_,
            "n_iterations": model.n_iterations_,
            "y_true": y_true,
        },
        result_path,
    )

    # အကျဉ်းချုပ် ကိန်းဂဏန်းများကို JSON အဖြစ် သိမ်း
    metrics = {
        "n_clusters": args.n_clusters,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_iterations": model.n_iterations_,
        "inertia": model.inertia_,
        "tolerance": args.tol,
        "seed": args.seed,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"Converged in {model.n_iterations_} iterations")
    print(f"Inertia (SSE): {model.inertia_:.4f}")
    print(f"Centroids:\n{model.centroids}")
    print(f"Wrote {clusters_path}")
    print(f"Wrote {inertia_path}")
    print(f"Wrote {result_path}")
    print(f"Wrote {metrics_path}")


def cmd_explain(_args: argparse.Namespace) -> None:
    """`explain` subcommand — မြန်မာ EXPLAIN.md အပြည့်အစုံကို print လုပ်သည်။"""
    if not EXPLAIN_MM.exists():
        raise FileNotFoundError(f"Explain guide not found: {EXPLAIN_MM}")
    print(EXPLAIN_MM.read_text(encoding="utf-8"), end="")


def build_cmd_parser() -> argparse.ArgumentParser:
    """argparse subcommands တည်ဆောက်သည်။

    set_defaults(func=...) ဖြင့် subcommand တိုင်းကို handler function ချိတ်သည်။
    ဥပမာ — အသုံးပြုသူက `data` ရွေးလျှင် args.func = cmd_data ဖြစ်သွားသည်။
    """
    p = argparse.ArgumentParser(description="PyTorch k-means clustering experiment")
    # required=True — data / run / explain တစ်ခုခု မဖြစ်မနေ ရွေးရမည်
    sub = p.add_subparsers(dest="command", required=True)

    # --- data ---
    data = sub.add_parser("data", help="Generate synthetic blob dataset")
    data.add_argument("--force", action="store_true", help="Regenerate even if blobs.csv exists")
    data.add_argument("--seed", type=int, default=SEED)
    data.set_defaults(func=cmd_data)  # ဤsubcommand အတွက် handler = cmd_data

    # --- run ---
    run = sub.add_parser("run", help="Fit k-means and write plots/metrics")
    run.add_argument("--n-clusters", type=int, default=N_CLUSTERS)
    run.add_argument("--max-iters", type=int, default=MAX_ITERS)
    run.add_argument("--tol", type=float, default=TOL)
    run.add_argument("--seed", type=int, default=SEED)
    run.set_defaults(func=cmd_run)  # ဤsubcommand အတွက် handler = cmd_run

    # --- explain (မြန်မာ) ---
    explain = sub.add_parser("explain", help="မြန်မာဘာသာဖြင့် k-means ရှင်းလင်းချက် ပြရန်")
    explain.set_defaults(func=cmd_explain)

    return p


def main() -> None:
    # 1) parser တည်ဆောက်  2) CLI args ဖတ်  3) ရွေးထားသော handler ကို ခေါ်
    parser = build_cmd_parser()
    args = parser.parse_args()
    args.func(args)  # ဥပမာ cmd_data(args) သို့မဟုတ် cmd_run(args)


if __name__ == "__main__":
    main()
