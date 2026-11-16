"""ပရောဂျက်တစ်ခုလုံး သုံးသော မူရင်းတန်ဖိုးများ (JS `config.js` နှင့် ဆင်တူ)။"""

from pathlib import Path

# __file__ = ဤဖိုင်၏ လမ်းကြောင်း
# parents[1] = src/ မှ တစ်ဆင့်အပေါ်တက် → project root
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"  # blobs.csv + centers.csv ထားသော ဖိုလ်ဒါ
OUTPUT_DIR = ROOT / "output"  # ပုံများ + result.json ထားသော ဖိုလ်ဒါ

# --- Synthetic blob ဒေတာ မူရင်းများ (dataset.py သုံး) ---
N_SAMPLES = 600  # အမှတ်အရေအတွက်
N_FEATURES = 2  # အမှတ်တစ်ခု၏ dimension — [x0, x1] (2D ပုံဆွဲနိုင်)
N_TRUE_CLUSTERS = 4  # ဒေတာထုတ်သည့်အခါ စိုက်သော စစ်မှန် blob အရေအတွက်
CLUSTER_STD = 0.75  # center တဝိုက် noise အရွယ် (ကြီးလေ → တိမ်ပိုပျံ့)
SEED = 42  # ကျပန်းထုတ်ခြင်း ထပ်တူရအောင်

# --- K-means မူရင်းများ (kmeans.py / main.py သုံး) ---
N_CLUSTERS = 4  # algorithm က ရှာမည့် အုပ်စုအရေအတွက်
MAX_ITERS = 100  # မပြီးသေးလျှင်ပင် ဤ iteration အရေအတွက်တွင် ရပ်
TOL = 1e-4  # centroid ရွေ့လျားမှု ဤအောက်ရောက်ရင် ရပ် (tolerance)
