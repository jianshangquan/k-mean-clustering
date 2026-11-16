# K-means (pure Python) — အဆင့်ဆင့် အပြည့်အစုံ ရှင်းလင်းချက်

ဤစာရွက်သည် ဤ repo လုပ်ပုံကို **တိတိကျကျ** လိုက်ရှင်းသည်။  
synthetic blob များ → pure-Python Lloyd k-means → ပုံ / metrics။

**Unsupervised clustering** ဖြစ်သည် — လေ့ကျင့်ရန် class label မလို။  
dataset ထဲရှိ true label များသည် *ပုံဆွဲကြည့်ရန်* သာ (blob များကို ပြန်ရှာနိုင်သလား)။

[English](../en/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)

---

## ၀။ ပုံကြီး

### ပုံသဏ္ဍာန် အမည်များ

| အမည် | အဓိပ္ပာယ် | မူရင်း ဥပမာ |
|------|-----------|-------------|
| `n_samples` | dataset ထဲတွင် အမှတ် ဘယ်နှစ်ခု ရှိသလဲ (အတန်းအရေအတွက်) | `600` |
| `n_features` | အမှတ်တစ်ခုကို ဂဏန်း ဘယ်နှစ်လုံးဖြင့် ဖော်ပြသလဲ (ကော်လံ / dimension) | `2` |
| `n_clusters` | algorithm က အုပ်စု ဘယ်နှစ်ခု ရှာရမည် | `4` |

Array ပုံသဏ္ဍာန်များ —

| ပုံသဏ္ဍာန် | အဓိပ္ပာယ် |
|-----------|-----------|
| `(n_samples, n_features)` | ဒေတာ matrix `X` — ဥပမာ `(600, 2)` |
| `(n_clusters, n_features)` | centroids — ဥပမာ `(4, 2)` |
| `(n_samples,)` | အမှတ်တိုင်းအတွက် label တစ်ခု — ဥပမာ `(600,)` |
| `(n_samples, n_clusters)` | အမှတ်တိုင်းမှ centroid တိုင်းသို့ အကွာအဝေး — ဥပမာ `(600, 4)` |

| အပိုင်း | အခန်းကဏ္ဍ |
|---------|-----------|
| **Data** | `dataset/blobs.csv` (+ `centers.csv`) — အမှတ်များ `X` ပုံသဏ္ဍာန် `(n_samples, n_features)` + optional true labels |
| **n_clusters** | algorithm က အုပ်စု ဘယ်နှစ်ခု ရှာရမည် |
| **Centroids** | အုပ်စုတစ်ခုစီ၏ mean vector၊ ပုံသဏ္ဍာန် `(n_clusters, n_features)` |
| **Assign** | အမှတ်တိုင်း → အနီးဆုံး centroid (squared Euclidean) |
| **Update** | centroid တိုင်း → သူ့အဖွဲ့ဝင်များ၏ mean |
| **Stop** | centroid များ အနည်းငယ်သာ ရွေ့ (`tol`) သို့မဟုတ် `max_iters` |
| **Inertia** | စုစုပေါင်း squared error (SSE) — နည်းလေ cluster တင်းကျပ်လေ |

```text
dataset/blobs.csv   (သို့မဟုတ် make data)
        │
        ▼  X (n_samples, n_features) ဖတ်ရန်   (src/dataset.py)
        │
        ▼  KMeans.fit                         (src/kmeans.py)
  ကျပန်းအမှတ်များမှ n_clusters centroid စတင်
        │
        ├─ assign: labels = argmin ||x − centroid||²
        ├─ update: centroid = mean({x : ထို cluster သို့ သတ်မှတ်ထားသောအမှတ်များ})
        └─ shift < tol အထိ ထပ်လုပ်
        │
        ▼  ပုံ + metrics                       (src/visualize.py, src/main.py)
  output/clusters.png
  output/inertia.png
  output/result.json
  output/metrics.json
```

**နားလည်ရန်:** cluster တိုင်းအတွက် အာကာသထဲတွင် “အလံ” (centroid) စိုက်ထားသည်ဟု စဉ်းစားပါ။  
အမှတ်တိုင်း အနီးဆုံးအလံသို့ သွားသည်။ ထို့နောက် အလံကို အဖွဲ့ဝင်များ၏ အလယ်သို့ ရွှေ့သည်။ ထပ်လုပ်သည်။  
အလံများသည် ထူထပ်သော တိမ်တိုက်များထဲသို့ ရွေ့ဝင်သွားသည်။

**ဘာကြောင့် pure Python လဲ?** အကွာအဝေးနှင့် mean များကို list / loop အဖြစ် မြင်နိုင်ရန် — `sklearn.cluster.KMeans` ကဲ့သို့ black box မဟုတ်။  
ဤနေရာတွင် neural net လေ့ကျင့်ခြင်း **မရှိ**။ k-means သည် gradient **မသုံး**။

---

## ၁။ ဘာပြဿနာကို ဖြေရှင်းနေသလဲ?

အာကာသထဲရှိ အမှတ်များကို `n_clusters` အုပ်စုခွဲချင်သည် — ဆင်တူသောအမှတ်များ အတူတူ။

| နည်းလမ်း | Label လိုသလား | ရလဒ် |
|----------|---------------|------|
| Classification (supervised) | လို | အမှတ်တိုင်း၏ class |
| **K-means (ဤ repo)** | မလို | cluster id `0…n_clusters−1` + centroids |

`src/config.py` မူရင်းတန်ဖိုးများ —

| Constant | Default | အဓိပ္ပာယ် |
|----------|---------|-----------|
| `N_SAMPLES` | 600 | `n_samples` — အမှတ်အရေအတွက် |
| `N_FEATURES` | 2 | `n_features` — အမှတ် vector အရှည် |
| `N_TRUE_CLUSTERS` | 4 | *ထုတ်လုပ်သည့်* blob အရေအတွက် |
| `N_CLUSTERS` | 4 | `n_clusters` — k-means က *ရှာမည့်* cluster အရေအတွက် |
| `MAX_ITERS` | 100 | iteration အများဆုံး |
| `TOL` | `1e-4` | centroid ရွေ့လျားမှု ဤအောက်ရောက်ရင် ရပ် |
| `SEED` | 42 | ထပ်တူရလဒ် |

`N_TRUE_CLUSTERS` (data) နှင့် `N_CLUSTERS` (algorithm) သည် ခလုတ်နှစ်ခု ကွဲသည်။  
demo တွင် တူအောင် ထားလေ့ရှိသော်လည်း 4-blob ဒေတာပေါ်တွင် `make run N_CLUSTERS=3` စမ်းနိုင်သည်။

---

## ၂။ ဒေတာ — blob များကို ဘယ်လိုလုပ်သလဲ

ဖိုင်: `src/dataset.py` → `generate_blobs`။

1. အချင်းဝက် 4 စက်ဝိုင်းပေါ်တွင် true center `n_clusters` ခု ထားသည် (2D အတွက် သင့်တော်)။
2. `n_features > 2` ဆိုလျှင် center တိုင်းသို့ random dimension ထပ်ပေါင်းသည်။
3. Center တိုင်းအတွက် ခန့်မှန်းခြေ `n_samples / n_clusters` အမှတ် —

```text
point = center + Normal(0, cluster_std²)   # မူရင်း std = 0.75
```

4. အမှတ်အားလုံးကို ရောမွှေသည်။ points+labels ကို `dataset/blobs.csv`၊ true centers ကို `dataset/centers.csv` သို့ သိမ်းသည်။

| အမည် | ပုံသဏ္ဍာန် (အရှည်ပုံစံ) | အဓိပ္ပာယ် |
|------|---------------------------|-----------|
| `X` | `(n_samples, n_features)` | k-means သို့ ပေးသော အမှတ်များ |
| `y` | `(n_samples,)` | **စစ်မှန်** blob id (ပုံအတွက်သာ) |
| `centers` | `(n_true_clusters, n_features)` | စစ်မှန် generating centers |

**`n_features`:** အမှတ် vector အရှည်။ `2` ဆိုလျှင် `(x0, x1)` — scatter plot လုပ်နိုင်။  
`10` ဆိုလျှင် ဂဏန်း ၁၀ လုံး — algorithm အလုပ်လုပ်ဆဲ၊ ပုံတွင် ပထမ ၂ ဝင်ရိုးသာ သုံးသည်။

**dataset ထဲက `n_clusters`:** စိုက်ထားသော blob အရေအတွက် = ground truth။  
`KMeans(...)` သို့ ပေးသော `n_clusters` / `N_CLUSTERS` နှင့် မတူသော ကိန်းရှင်ဖြစ်သည်။

---

## ၃။ Algorithm — Lloyd’s k-means

ဖိုင်: `src/kmeans.py`။

### ၃.၁ Centroid စတင်ခြင်း

```text
X မှ မတူသော အတန်း n_clusters ခု ကျပန်းရွေး
  → centroids ပုံသဏ္ဍာန် (n_clusters, n_features)
```

ကုဒ်: `_init_centroids` သည် `random.Random(seed)` သုံး၍ ထပ်တူရအောင် လုပ်သည်။

Init ကံဆိုးလျှင် local optimum ရနိုင်သည်။ ဤ demo သည် data မှ ကျပန်းရွေးခြင်းဖြစ်ပြီး k-means++ မဟုတ်။

### ၃.၂ Assign အဆင့်

အမှတ် `x_i` နှင့် centroid `c[cluster_idx]` တိုင်းအတွက် —

```text
d²(i, cluster_idx) = feature တိုင်းပေါ် sum (x_i[feature] − c[cluster_idx][feature])²
label_i            = cluster များပေါ် argmin  d²(i, cluster_idx)
```

`_assign_labels` / `_squared_distance` ရှိ nested loop —

```text
for each point          →  (n_samples, 1, n_features)
for each centroid  →  (1, n_clusters, n_features)
ခြားနားချက်            →  (n_samples, n_clusters, n_features)
n_features ပေါ် sum     →  (n_samples, n_clusters)   # squared distances
n_clusters ပေါ် argmin  →  (n_samples,)              # labels
```

### ၃.၃ Update အဆင့်

`cluster_idx` တိုင်းအတွက် —

```text
c[cluster_idx] ← label_i = cluster_idx ဖြစ်သော X[i] အားလုံး၏ mean
```

Cluster တစ်ခုတွင် အမှတ် **မရှိ** (empty) ဆိုလျှင် ဤကုဒ်သည် centroid အဟောင်းကို **ထားရှိ**ပြီး မပျက်စီးစေ။

### ၃.၄ Iteration တစ်ပတ်လုံး

```text
labels     = assign(X, centroids)
new_c      = update(X, labels)
shift      = cluster များပေါ် max || new_c[cluster_idx] − centroids[cluster_idx] ||₂
inertia    = Σ_i || X[i] − centroids[label_i] ||²
centroids  = new_c
shift < tol ဆိုရင် ရပ်
```

Inertia ကို iteration တိုင်း မှတ်သည် → `output/inertia.png`။

---

## ၄။ ဥပမာ အသေး (feature ၂ ခု၊ cluster ၂ ခု)

```text
X = [(0,0), (0,1), (5,5), (5,6)]
init centroids = (0,0) နှင့် (5,5)
```

**Assign**

| အမှတ် | (0,0) သို့ d² | (5,5) သို့ d² | Label |
|------|---------------|---------------|-------|
| (0,0) | 0 | 50 | 0 |
| (0,1) | 1 | 41 | 0 |
| (5,5) | 50 | 0 | 1 |
| (5,6) | 61 | 1 | 1 |

**Update**

```text
c0 = mean{(0,0),(0,1)} = (0, 0.5)
c1 = mean{(5,5),(5,6)} = (5, 5.5)
```

နောက် assign တွင် များသောအားဖြင့် အတူတူပင် → shift သေး → ရပ်။

---

## ၅။ CLI ချိတ်ဆက်ပုံ

`src/main.py` —

| အမိန့် | လုပ်ဆောင်ချက် |
|------|----------------|
| `python3 src/main.py data` | `dataset/blobs.csv` (+ `centers.csv`) ထုတ် / သိမ်း |
| `python3 src/main.py run --n-clusters 4` | fit လုပ်ပြီး ပုံ + `result.json` + `metrics.json` |

`make run` သည် `run` ၏ အလွှာပါး wrapper ဖြစ်သည်။

Fit ပြီးနောက် `predict(X_new)` သည် အေးခဲထားသော centroids ဖြင့် **assign** သာ ထပ်လုပ်သည် — update မလုပ်။

---

## ၆။ Output ဖတ်နည်း

| ဖိုင် | အကြောင်းအရာ |
|------|-------------|
| `output/clusters.png` | ခန့်မှန်း label အရ အရောင်၊ အနက် `X` = သင်ယူရသော centroids၊ အဖြူ စက်ဝိုင်း = true centers |
| `output/inertia.png` | SSE vs iteration (ကျပြီး ပြားသင့်) |
| `output/result.json` | lists: centroids, labels, history, … |
| `output/metrics.json` | `n_clusters`, `n_iters`, နောက်ဆုံး `inertia`, seed |

Inertia က အဆင့်အနည်းငယ်အတွင်း (ဤ toy data တွင် မကြာခဏ ၃–၁၀) ပြင်းပြင်းကျပြီး ပြားသွားလျှင် အလံများ တိမ်ထဲ ရောက်ပြီးသားဟု ဆိုနိုင်သည်။

---

## ၇။ n_clusters ရွေးခြင်း (elbow အတွေး)

Notebook သည် `n_clusters = 1…8` ကို စကန်ဖတ်ပြီး inertia ဆွဲသည်။

```text
n_clusters ကြီးလေ  →  inertia ကျနိုင် / တူညီနိုင်သာ
                       (centroid ပိုများလျှင် ပိုမိုကောင်း / တူညီအောင် fit နိုင်)
```

**Elbow** ကို ရှာပါ — အစတွင် ကျမြန်၊ နောက်ပိုင်း အကျိုးနည်း။  
ကျွန်ုပ်တို့၏ 4-blob ဒေတာတွင် elbow သည် `n_clusters=4` အနီးဖြစ်လေ့ရှိသည်။

Elbow သည် heuristic သာ — “စစ်မှန် cluster အရေအတွက်” ကို သက်သေမပြ။

---

## ၈။ K-means ယူဆချက် / မအောင်မြင်နိုင်သောအခါ

| ယူဆချက် / ကန့်သတ် | အကျိုးသက်ရောက်မှု |
|-------------------|-------------------|
| ဘောလုံးပုံသဏ္ဍာန်အနီး cluster (Euclidean mean) | ရှည်လျား / ကွင်းပုံ အုပ်စု → အံမဝင် |
| `n_clusters` ကို ကြိုရွေးရ | `n_clusters` မှားလျှင် ပေါင်း / ခွဲမက် |
| Init ကို အာရုံခံ | seed မတူ → local optima မတူ |
| Cluster variance ကွာခြားလွန်း | blob အကြီးတစ်ခုက centroid “ခိုး” နိုင် |
| Neural network မဟုတ် | `loss.backward()` မရှိ — geometry ထပ်လုပ်ခြင်းသာ |

---

## ၉။ ချိန်ညှိဇယား — အတွေး → ကုဒ်

| အတွေး | ကုဒ် |
|------|------|
| မူရင်း hyperparams | `src/config.py` |
| `X` တည်ဆောက် / ဖတ် | `src/dataset.py` |
| Init / assign / update / stop | `src/kmeans.py` (`KMeans.fit`) |
| Scatter + inertia မျဉ်း | `src/visualize.py` |
| CLI | `src/main.py` |
| Interactive | `jupyter-notebook/kmeans.ipynb` |

---

## ၁၀။ ကိုယ်တိုင် အလုပ်လုပ်ကြည့်ရန်

```bash
make install
make data
make run
# သို့မဟုတ် jupyter-notebook/kmeans.ipynb ဖွင့်ပါ
```

ထို့နောက် `output/clusters.png` ဖွင့်ပြီး အနက် `X` များကို အဖြူ true centers နှင့် နှိုင်းယှဉ်ပါ —  
ဤ dataset တွင် `n_clusters=4` ဆိုလျှင် နီးနီးကပ်ကပ် ကိုက်ညီသင့်သည်။
