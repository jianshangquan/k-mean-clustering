# K-means（纯 Python）— 完整逐步说明

本文按本仓库的真实流程讲解：合成 blob 数据 → 纯 Python 实现的 Lloyd k-means → 出图与指标。

这是**无监督聚类**：训练时不用类别标签。数据集里的真实标签只用于*画图对照*，看算法有没有找回那些团。

[English](../en/EXPLAIN.md) · [မြန်မာမူ](../mm/EXPLAIN.md)

---

## 0. 总览

### 形状命名

| 名称 | 含义 | 默认例子 |
|------|------|----------|
| `n_samples` | 数据集里有多少个点（行数） | `600` |
| `n_features` | 每个点用多少个数描述（列数 / 维度） | `2` |
| `n_clusters` | 算法要找多少个组 | `4` |

张量形状：

| 形状 | 含义 |
|------|------|
| `(n_samples, n_features)` | 数据矩阵 `X` — 例如 `(600, 2)` |
| `(n_clusters, n_features)` | 质心 — 例如 `(4, 2)` |
| `(n_samples,)` | 每个点一个标签 — 例如 `(600,)` |
| `(n_samples, n_clusters)` | 每个点到每个质心的距离 — 例如 `(600, 4)` |

| 部分 | 作用 |
|------|------|
| **数据** | `dataset/blobs.csv`（+ `centers.csv`）— 点集 `X`，形状 `(n_samples, n_features)`，以及可选的真实标签 |
| **n_clusters** | 我们要求算法找出多少组 |
| **质心（centroids）** | 每组一个均值向量，形状 `(n_clusters, n_features)` |
| **分配（assign）** | 每个点 → 最近的质心（平方欧氏距离） |
| **更新（update）** | 每个质心 → 其成员点的均值 |
| **停止** | 质心几乎不动（`tol`）或达到 `max_iters` |
| **惯性（inertia）** | 总平方误差 SSE — 越小簇越紧 |

```text
dataset/blobs.csv   （或 make data）
        │
        ▼  加载 X (n_samples, n_features)   (src/dataset.py)
        │
        ▼  KMeans.fit                       (src/kmeans.py)
  从随机样本点初始化 n_clusters 个质心
        │
        ├─ 分配: labels = argmin ||x − centroid||²
        ├─ 更新: centroid = mean({x : 分到该簇的点})
        └─ 重复直到 shift < tol
        │
        ▼  图与指标                         (src/visualize.py, src/main.py)
  output/clusters.png
  output/inertia.png
  output/result.json
  output/metrics.json
```

**直觉：** 给每个簇在空间里插一面“旗子”（质心）。每个点投靠最近的旗子。然后把旗子挪到成员的正中间。重复。旗子会漂进稠密的团块里。

**为什么用纯 Python？** 距离和均值都是可读的列表循环运算，不是黑盒的 `sklearn.cluster.KMeans`。这里**没有**神经网络训练；k-means **不用**梯度。

---

## 1. 在解决什么问题？

有一堆空间中的点，想把它们**划分**成 `n_clusters` 组相近的点。

| 做法 | 需要标签？ | 输出 |
|------|------------|------|
| 分类（有监督） | 需要 | 每个点的类别 |
| **K-means（本仓库）** | 不需要 | 簇编号 `0…n_clusters−1` + 质心 |

`src/config.py` 中的默认值：

| 常量 | 默认 | 含义 |
|------|------|------|
| `N_SAMPLES` | 600 | `n_samples` — 点的个数 |
| `N_FEATURES` | 2 | `n_features` — 每个点向量的长度 |
| `N_TRUE_CLUSTERS` | 4 | *生成* 数据时种下多少个团 |
| `N_CLUSTERS` | 4 | `n_clusters` — k-means *要找* 多少个簇 |
| `MAX_ITERS` | 100 | 迭代上限 |
| `TOL` | `1e-4` | 质心最大移动小于此值则停止 |
| `SEED` | 42 | 可复现 |

`N_TRUE_CLUSTERS`（数据）和 `N_CLUSTERS`（算法）是两个旋钮。演示时常设成一样，但你可以在 4 团数据上跑 `make run N_CLUSTERS=3` 看错配效果。

---

## 2. 数据：blob 怎么生成

文件：`src/dataset.py` → `generate_blobs`。

1. 在半径为 4 的圆上放置 `n_clusters` 个真实中心（方便 2D 布局）。
2. 若 `n_features > 2`，给每个中心再拼上额外的随机维度。
3. 对每个中心，大约采样 `n_samples / n_clusters` 个点：

```text
point = center + Normal(0, cluster_std²)   # 默认 std = 0.75
```

4. 打乱所有点。把点与标签存到 `dataset/blobs.csv`，真实中心存到 `dataset/centers.csv`。

| 名称 | 形状（完整写法） | 含义 |
|------|------------------|------|
| `X` | `(n_samples, n_features)` | 交给 k-means 的点 |
| `y` | `(n_samples,)` | **真实**团编号（仅画图用） |
| `centers` | `(n_true_clusters, n_features)` | 真实生成中心 |

**`n_features`：** 每个点向量的长度。为 `2` 时点是 `(x0, x1)`，可直接散点图。为 `10` 时每个点有 10 个数 — 算法照常跑；画图只用前两维。

**数据集里的 `n_clusters`：** 种下的团数量 = 真值。不等于传给 `KMeans(...)` 的 `n_clusters` / `N_CLUSTERS`。

---

## 3. 算法：Lloyd 的 k-means

文件：`src/kmeans.py`。

### 3.1 初始化质心

```text
从 X 中随机抽 n_clusters 个互不相同的行
  → centroids 形状 (n_clusters, n_features)
```

代码：`_init_centroids` 用 `random.Random(seed)`，保证可复现。

初始化运气不好会影响结果（局部最优）。本演示是“从数据里随机抽”，不是 k-means++。

### 3.2 分配步骤

对每个点 `x_i`、每个质心 `c[cluster_idx]`：

```text
d²(i, cluster_idx) = 对每个特征求和 (x_i[feature] − c[cluster_idx][feature])²
label_i            = 在各个簇上取 argmin  d²(i, cluster_idx)
```

`_assign_labels` / `_squared_distance` 中的双重循环：

```text
for each point          →  (n_samples, 1, n_features)
for each centroid  →  (1, n_clusters, n_features)
相减                    →  (n_samples, n_clusters, n_features)
对 n_features 求和      →  (n_samples, n_clusters)   # 平方距离
对 n_clusters 取 argmin →  (n_samples,)              # 标签
```

### 3.3 更新步骤

对每个 `cluster_idx`：

```text
c[cluster_idx] ← 所有 label_i = cluster_idx 的 X[i] 的均值
```

若某簇**没有**任何点（空簇），本实现**保留**旧质心，避免崩溃。

### 3.4 完整一轮

```text
labels     = assign(X, centroids)
new_c      = update(X, labels)
shift      = 对各簇取 max || new_c[cluster_idx] − centroids[cluster_idx] ||₂
inertia    = Σ_i || X[i] − centroids[label_i] ||²
centroids  = new_c
若 shift < tol 则停止
```

每轮记录 inertia → `output/inertia.png`。

---

## 4. 微型数值例子（2 个特征，2 个簇）

假设：

```text
X = [(0,0), (0,1), (5,5), (5,6)]
初始质心 = (0,0) 与 (5,5)
```

**分配**

| 点 | 到 (0,0) 的 d² | 到 (5,5) 的 d² | 标签 |
|----|----------------|----------------|------|
| (0,0) | 0 | 50 | 0 |
| (0,1) | 1 | 41 | 0 |
| (5,5) | 50 | 0 | 1 |
| (5,6) | 61 | 1 | 1 |

**更新**

```text
c0 = mean{(0,0),(0,1)} = (0, 0.5)
c1 = mean{(5,5),(5,6)} = (5, 5.5)
```

下一轮分配通常不变 → shift 变得很小 → 停止。

---

## 5. CLI 如何串起来

`src/main.py`：

| 命令 | 作用 |
|------|------|
| `python3 src/main.py data` | 生成 / 保存 `dataset/blobs.csv`（+ `centers.csv`） |
| `python3 src/main.py run --n-clusters 4` | 拟合，写出图与 `result.json`、`metrics.json` |

`make run` 是对 `run` 的薄封装。

拟合后，`predict(X_new)` 只用冻结的质心再做一次**分配**，不再更新。

---

## 6. 怎么读输出

| 文件 | 内容 |
|------|------|
| `output/clusters.png` | 按预测标签着色；黑色 `X` = 学到的质心；白圈 = 真实中心 |
| `output/inertia.png` | SSE 随迭代（应先降后平） |
| `output/result.json` | 列表：centroids、labels、history 等 |
| `output/metrics.json` | `n_clusters`、`n_iters`、最终 `inertia`、seed |

若 inertia 在几步内（玩具数据上常 3–10 步）急降后平台，说明旗子已经进了云团。

---

## 7. 如何选 n_clusters（肘部法直觉）

笔记本会扫 `n_clusters = 1…8` 并画 inertia。

```text
n_clusters 越大  →  inertia 只会降或持平
                   （更多质心总能拟合得一样好或更好）
```

找**肘部**：前期下降很快，之后收益变小。对我们的 4 团数据，肘部常在 `n_clusters=4` 附近。

肘部法是启发式，不是“真实簇数”的证明。

---

## 8. K-means 的假设与失效情况

| 假设 / 限制 | 影响 |
|-------------|------|
| 偏球形的簇（用欧氏均值） | 细长、环形结构 → 拟合差 |
| 必须事先选 `n_clusters` | `n_clusters` 错了会合并或拆碎 |
| 对初始化敏感 | 不同 seed → 不同局部最优 |
| 簇方差不宜差太悬殊 | 一个超大团可能“抢走”质心 |
| 不是神经网络 | 没有 `loss.backward()`；只是迭代几何 |

---

## 9. 对照：想法 → 代码

| 想法 | 代码 |
|------|------|
| 默认超参 | `src/config.py` |
| 构建 / 加载 `X` | `src/dataset.py` |
| 初始化 / 分配 / 更新 / 停止 | `src/kmeans.py`（`KMeans.fit`） |
| 散点与 inertia 曲线 | `src/visualize.py` |
| 命令行 | `src/main.py` |
| 交互演示 | `jupyter-notebook/kmeans.ipynb` |

---

## 10. 自己跑一遍

```bash
make install
make data
make run
# 或打开 jupyter-notebook/kmeans.ipynb
```

然后打开 `output/clusters.png`，把黑色 `X` 和白色真实中心对比 — 在本数据集上、当 `n_clusters=4` 时，它们应几乎重合。
