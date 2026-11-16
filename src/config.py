"""ပရောဂျက်တလွှား သုံးသော မူရင်းလမ်းကြောင်းများနှင့် hyperparameters။"""

from pathlib import Path

# ဤဖိုင်၏ parent တစ်ဆင့်အပေါ် = repo root (k-mean-clustering/)
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"  # blobs.csv, centers.csv
OUTPUT_DIR = ROOT / "output"  # plots, result.pt, metrics.json

# --- Synthetic blob ဒေတာ မူရင်းများ (dataset.py) ---
N_SAMPLES = 600  # n_samples — အမှတ်အရေအတွက်
N_FEATURES = 2  # n_features — အမှတ်တစ်ခု၏ dimension (2 = scatter plot လုပ်နိုင်)
N_TRUE_CLUSTERS = 4  # ဒေတာထုတ်သည့်အခါ စိုက်သော blob / true center အရေအတွက်
CLUSTER_STD = 0.75  # blob တစ်ခုစီ၏ noise စံသွေဖည် (သေး → တင်းကျပ်၊ ကြီး → ပျံ့)
SEED = 42  # ကျပန်းထုတ်ခြင်း ထပ်တူရအောင်

# --- K-means မူရင်းများ (kmeans.py / main.py run) ---
N_CLUSTERS = 4  # n_clusters — algorithm က ရှာမည့် အုပ်စုအရေအတွက် (true clusters နှင့် မတူနိုင်)
MAX_ITERS = 100  # iteration အများဆုံး
TOL = 1e-4  # tolerance — centroid max ရွေ့လျားမှု ဤအောက်ရောက်ရင် ရပ်
