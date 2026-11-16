"""K-means clustering implemented with PyTorch tensors.

Lloyd’s k-means —
  1) centroid များ စတင်
  2) အမှတ်တိုင်းကို အနီးဆုံး centroid သို့ သတ်မှတ် (assign)
  3) centroid ကို အဖွဲ့ဝင်များ၏ mean သို့ ရွှေ့ (update)
  4) ရွေ့လျားမှု < tolerance သို့မဟုတ် max_iterations အထိ ထပ်လုပ်
gradient / neural net မသုံး — tensor ဂဏန်းသင်္ချာသာ။
"""

from __future__ import annotations

import torch


class KMeans:
    def __init__(
        self,
        n_clusters: int,
        max_iterations: int = 100,
        tolerance: float = 1e-4,
        seed: int | None = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = n_clusters  # ရှာမည့် အုပ်စုအရေအတွက်
        self.max_iterations = max_iterations  # iteration အများဆုံး
        # tolerance — centroid max ရွေ့လျားမှု ဤအောက်ရောက်ရင် ရပ်
        self.tolerance = tolerance
        self.seed = seed  # centroid စတင်ခြင်း ပြန်ထုတ်နိုင်ရန်

        # fit() ပြီးမှ ပြည့်မည်
        self.centroids: torch.Tensor | None = None  # (n_clusters, n_features)
        self.labels_: torch.Tensor | None = None  # အမှတ်တိုင်း၏ cluster id
        self.inertia_: float | None = None  # စုစုပေါင်း SSE (squared error)
        self.n_iterations_: int = 0  # အမှန်တကယ် လုပ်ခဲ့သော iteration အရေအတွက်
        self.history_: list[float] = []  # iteration တိုင်း၏ inertia

    def _init_centroids(self, points: torch.Tensor) -> torch.Tensor:
        """ဒေတာမှ ကျပန်းအမှတ် n_clusters ခုကို centroid အဖြစ် ရွေးသည်။"""
        n_samples = points.shape[0]
        generator = torch.Generator(device=points.device)
        if self.seed is not None:
            generator.manual_seed(self.seed)
        sample_indices = torch.randperm(
            n_samples, generator=generator, device=points.device
        )[: self.n_clusters]
        return points[sample_indices].clone()

    @staticmethod
    def _pairwise_squared_distances(
        points: torch.Tensor, centroids: torch.Tensor
    ) -> torch.Tensor:
        """အမှတ်တိုင်း ↔ centroid တိုင်း squared Euclidean အကွာအဝေး။

        Broadcasting —
          points:    (n_samples, 1, n_features)
          centroids: (1, n_clusters, n_features)
          ရလဒ်:     (n_samples, n_clusters)
        """
        return ((points.unsqueeze(1) - centroids.unsqueeze(0)) ** 2).sum(dim=-1)

    def _update_centroids(
        self,
        points: torch.Tensor,
        cluster_labels: torch.Tensor,
        centroids: torch.Tensor,
    ) -> torch.Tensor:
        """cluster တိုင်း၏ centroid ကို အဖွဲ့ဝင်များ၏ mean သို့ အသစ်တင်သည်။"""
        new_centroids = centroids.clone()
        for cluster_idx in range(self.n_clusters):
            in_cluster = cluster_labels == cluster_idx
            if in_cluster.any():
                new_centroids[cluster_idx] = points[in_cluster].mean(dim=0)
            # empty cluster — အမှတ်မရှိ → centroid အဟောင်း ထားရှိ
        return new_centroids

    def fit(self, points: torch.Tensor) -> "KMeans":
        """points ပေါ်တွင် assign → update ထပ်လုပ်ပြီး centroids / labels သိမ်းသည်။"""
        if points.ndim != 2:
            raise ValueError(
                f"points must be 2D (n_samples, n_features), got shape {tuple(points.shape)}"
            )
        if points.shape[0] < self.n_clusters:
            raise ValueError("Need at least n_clusters samples")

        points = points.float()
        centroids = self._init_centroids(points)
        self.history_ = []

        cluster_labels = torch.empty(points.shape[0], dtype=torch.long, device=points.device)
        inertia = 0.0

        for iteration in range(1, self.max_iterations + 1):
            # Assign — အနီးဆုံး centroid ၏ index = label
            squared_distances = self._pairwise_squared_distances(points, centroids)
            cluster_labels = squared_distances.argmin(dim=1)

            # Update — အဖွဲ့ mean များဖြင့် centroid အသစ်
            new_centroids = self._update_centroids(points, cluster_labels, centroids)

            max_centroid_shift = (
                torch.norm(new_centroids - centroids, dim=1).max().item()
            )
            # inertia = သတ်မှတ်ထားသော centroid သို့ squared error စုစုပေါင်း
            inertia = (
                squared_distances.gather(1, cluster_labels.unsqueeze(1)).sum().item()
            )
            self.history_.append(inertia)

            centroids = new_centroids
            self.n_iterations_ = iteration
            if max_centroid_shift < self.tolerance:
                break

        self.centroids = centroids
        self.labels_ = cluster_labels
        self.inertia_ = float(inertia)
        return self

    def predict(self, points: torch.Tensor) -> torch.Tensor:
        """သင်ယူပြီးသား centroids ဖြင့် label သာ ပြန်တွက် (ထပ်မ update)။"""
        if self.centroids is None:
            raise RuntimeError("Call fit() before predict()")
        points = points.float()
        return self._pairwise_squared_distances(points, self.centroids).argmin(dim=1)

    def fit_predict(self, points: torch.Tensor) -> torch.Tensor:
        """fit() လုပ်ပြီး labels_ ကို ချက်ချင်း ပြန်ပေးသည်။"""
        self.fit(points)
        assert self.labels_ is not None
        return self.labels_
