"""Pure Python list များဖြင့် K-means (NumPy / PyTorch မသုံး)။

အမှတ်တစ်ခု = ဂဏန်း list —
  point = [x0, x1]                    # feature ၂ ခု
  points = [[x0, x1], [x0, x1], ...]

Lloyd algorithm —
  1) centroid များ စတင်ရွေး
  2) အမှတ်တိုင်းကို အနီးဆုံး centroid သို့ သတ်မှတ် (assign)
  3) centroid ကို အဖွဲ့ဝင်များ၏ mean သို့ ရွှေ့ (update)
  4) ရွေ့လျားမှု < tolerance (သို့မဟုတ် max_iterations) အထိ ထပ်လုပ်
"""

from __future__ import annotations

import math
import random


class KMeans:
    """K-means မော်ဒယ် — fit() ဖြင့် လေ့ကျင့်၊ predict() ဖြင့် label ခန့်မှန်း။"""

    def __init__(
        self,
        n_clusters: int,
        max_iterations: int = 100,
        tolerance: float = 1e-4,
        seed: int | None = 42,
    ) -> None:
        # constructor parameters
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")

        self.n_clusters = n_clusters  # ရှာမည့် အုပ်စုအရေအတွက်
        self.max_iterations = max_iterations  # iteration အများဆုံး
        self.tolerance = tolerance  # centroid ရွေ့လျားမှု ရပ်တန့်စံ
        self.seed = seed  # စတင်ရွေးချယ်မှု ပြန်ထုတ်နိုင်ရန်

        # fit() ပြီးမှ ပြည့်မည်
        self.centroids: list[list[float]] | None = None  # သင်ယူပြီး centroid များ
        self.labels_: list[int] | None = None  # အမှတ်တိုင်း၏ cluster id
        self.inertia_: float | None = None  # စုစုပေါင်း squared error (SSE)
        self.n_iterations_: int = 0  # အမှန်တကယ် လုပ်ခဲ့သော iteration
        self.history_: list[float] = []  # iteration တိုင်း၏ inertia

    def _copy_point(self, point: list[float]) -> list[float]:
        # မူရင်း list မပြောင်းစေရန် ကော်ပီယူ (JS: point.slice())
        return point[:]

    def _init_centroids(self, points: list[list[float]]) -> list[list[float]]:
        """ဒေတာမှ ကျပန်းအမှတ် n_clusters ခုကို စတင် centroid အဖြစ် ရွေးသည်။"""
        rng = random.Random(self.seed)
        indices = list(range(len(points)))
        rng.shuffle(indices)  # အညွှန်းများကို ရောမွှေ

        centroids: list[list[float]] = []
        for i in range(self.n_clusters):
            centroids.append(self._copy_point(points[indices[i]]))
        return centroids

    def _squared_distance(self, point_a: list[float], point_b: list[float]) -> float:
        """Squared Euclidean အကွာအဝေး — (a0−b0)² + (a1−b1)² + …

        အနီးဆုံးရွေးရန် sqrt မလို (အဆင့်သတ်မှတ်ခြင်း အတူတူ)။
        """
        total = 0.0
        for i in range(len(point_a)):
            diff = point_a[i] - point_b[i]
            total += diff * diff
        return total

    def _assign_labels(
        self,
        points: list[list[float]],
        centroids: list[list[float]],
    ) -> tuple[list[int], float]:
        """အမှတ်တိုင်းကို အနီးဆုံး centroid သို့ သတ်မှတ်သည်။

        ပြန်ပေး —
          labels  — အမှတ်တိုင်း၏ cluster id
          inertia — assigned centroid သို့ squared error စုစုပေါင်း
        """
        labels: list[int] = []
        inertia = 0.0

        for point in points:
            # ပထမဆုံး centroid 0 ကို အနီးဆုံးဟု ယူဆ၊ ကျန်များကို စစ်
            # "အနီးဆုံး" = squared Euclidean အသေးဆုံး (sqrt မလို)
            best_label = 0
            best_distance = self._squared_distance(point, centroids[0])

            # ဤအမှတ်ကို centroid အားလုံးနှင့် နှိုင်းယှဉ်၊ အနီးဆုံးကို ထား
            for cluster_idx in range(1, len(centroids)):
                distance = self._squared_distance(point, centroids[cluster_idx])
                if distance < best_distance:
                    best_distance = distance
                    best_label = cluster_idx  # ပိုနီး → ဤအုပ်စုသို့ သတ်မှတ်

            labels.append(best_label)  # ဤအမှတ်၏ cluster id
            inertia += best_distance  # စုစုပေါင်း SSE ထဲသို့ ပေါင်း

        return labels, inertia

    def _update_centroids(
        self,
        points: list[list[float]],
        labels: list[int],
        old_centroids: list[list[float]],
    ) -> list[list[float]]:
        """cluster တိုင်း၏ centroid အသစ် = အဖွဲ့ဝင်များ၏ mean။"""
        n_features = len(points[0])
        new_centroids: list[list[float]] = []

        for cluster_idx in range(self.n_clusters):
            # ဤ cluster သို့ သတ်မှတ်ထားသော အမှတ်များကို စု
            members: list[list[float]] = []
            for i in range(len(points)):
                if labels[i] == cluster_idx:
                    members.append(points[i])

            if len(members) == 0:
                # အလွတ် cluster → centroid အဟောင်း ထား (မပျက်စီးစေရန်)
                new_centroids.append(self._copy_point(old_centroids[cluster_idx]))
                continue

            # feature တိုင်း၏ ပျမ်းမျှ
            mean_point: list[float] = []
            for feature_idx in range(n_features):
                total = 0.0
                for member in members:
                    total += member[feature_idx]
                mean_point.append(total / len(members))

            new_centroids.append(mean_point)

        return new_centroids

    def _max_centroid_shift(
        self,
        old_centroids: list[list[float]],
        new_centroids: list[list[float]],
    ) -> float:
        """centroid များအနက် အကြီးဆုံး Euclidean ရွေ့လျားမှု (L2)။"""
        max_shift = 0.0
        for i in range(len(old_centroids)):
            # squared distance ယူပြီး sqrt → တကယ့် အကွာအဝေး
            shift = math.sqrt(
                self._squared_distance(old_centroids[i], new_centroids[i])
            )
            if shift > max_shift:
                max_shift = shift
        return max_shift

    def fit(self, points: list[list[float]]) -> "KMeans":
        """points ပေါ်တွင် assign → update ထပ်လုပ်ပြီး မော်ဒယ်ကို သိမ်းသည်။"""
        if points is None or len(points) == 0:
            raise ValueError("points must be a non-empty array")

        n_features = len(points[0])
        for point in points:
            if len(point) != n_features:
                raise ValueError("all points must have the same number of features")

        if len(points) < self.n_clusters:
            raise ValueError("Need at least n_clusters samples")

        # float list အဖြစ် ကော်ပီယူ
        clean_points: list[list[float]] = []
        for point in points:
            clean_points.append([float(value) for value in point])

        centroids = self._init_centroids(clean_points)
        self.history_ = []

        labels: list[int] = []
        inertia = 0.0

        for iteration in range(1, self.max_iterations + 1):
            # ၁) assign — အနီးဆုံး centroid သို့ သတ်မှတ်
            labels, inertia = self._assign_labels(clean_points, centroids)
            # ၂) update — mean သို့ ရွှေ့
            new_centroids = self._update_centroids(clean_points, labels, centroids)
            # ၃) ရွေ့လျားမှု စစ်
            shift = self._max_centroid_shift(centroids, new_centroids)
            self.history_.append(inertia)

            centroids = new_centroids
            self.n_iterations_ = iteration

            if shift < self.tolerance:
                break  # တည်ငြိမ်ပြီ → ရပ်

        self.centroids = centroids
        self.labels_ = labels
        self.inertia_ = float(inertia)
        return self  # chaining လုပ်နိုင် — model.fit(points).predict(...)

    def predict(self, points: list[list[float]]) -> list[int]:
        """သင်ယူပြီးသား centroids ဖြင့် label သာ ပြန်တွက် (ထပ်မ update)။"""
        if self.centroids is None:
            raise RuntimeError("Call fit() before predict()")

        clean_points: list[list[float]] = []
        for point in points:
            clean_points.append([float(value) for value in point])

        labels, _inertia = self._assign_labels(clean_points, self.centroids)
        return labels

    def fit_predict(self, points: list[list[float]]) -> list[int]:
        """fit() လုပ်ပြီး labels_ ကို ချက်ချင်း ပြန်ပေးသည်။"""
        self.fit(points)
        if self.labels_ is None:
            raise RuntimeError("fit() did not produce labels")
        return self.labels_
