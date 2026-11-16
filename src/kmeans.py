"""K-means clustering implemented with PyTorch tensors."""

from __future__ import annotations

import torch


class KMeans:
    def __init__(
        self,
        n_clusters: int,
        max_iters: int = 100,
        tol: float = 1e-4,
        seed: int | None = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.seed = seed

        self.centroids: torch.Tensor | None = None
        self.labels_: torch.Tensor | None = None
        self.inertia_: float | None = None
        self.n_iters_: int = 0
        self.history_: list[float] = []

    def _init_centroids(self, X: torch.Tensor) -> torch.Tensor:
        n_samples = X.shape[0]
        generator = torch.Generator(device=X.device)
        if self.seed is not None:
            generator.manual_seed(self.seed)
        indices = torch.randperm(n_samples, generator=generator, device=X.device)[
            : self.n_clusters
        ]
        return X[indices].clone()

    @staticmethod
    def _pairwise_sq_dists(X: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        # (n_samples, 1, n_features) - (1, n_clusters, n_features)
        # → (n_samples, n_clusters)
        return ((X.unsqueeze(1) - centroids.unsqueeze(0)) ** 2).sum(dim=-1)

    def _update_centroids(
        self, X: torch.Tensor, labels: torch.Tensor, centroids: torch.Tensor
    ) -> torch.Tensor:
        new_centroids = centroids.clone()
        for cluster_idx in range(self.n_clusters):
            mask = labels == cluster_idx
            if mask.any():
                new_centroids[cluster_idx] = X[mask].mean(dim=0)
            # empty cluster: keep previous centroid
        return new_centroids

    def fit(self, X: torch.Tensor) -> "KMeans":
        if X.ndim != 2:
            raise ValueError(
                f"X must be 2D (n_samples, n_features), got shape {tuple(X.shape)}"
            )
        if X.shape[0] < self.n_clusters:
            raise ValueError("Need at least n_clusters samples")

        X = X.float()
        centroids = self._init_centroids(X)
        self.history_ = []

        for i in range(1, self.max_iters + 1):
            dists = self._pairwise_sq_dists(X, centroids)
            labels = dists.argmin(dim=1)
            new_centroids = self._update_centroids(X, labels, centroids)

            shift = torch.norm(new_centroids - centroids, dim=1).max().item()
            inertia = dists.gather(1, labels.unsqueeze(1)).sum().item()
            self.history_.append(inertia)

            centroids = new_centroids
            self.n_iters_ = i
            if shift < self.tol:
                break

        self.centroids = centroids
        self.labels_ = labels
        self.inertia_ = float(inertia)
        return self

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        if self.centroids is None:
            raise RuntimeError("Call fit() before predict()")
        X = X.float()
        return self._pairwise_sq_dists(X, self.centroids).argmin(dim=1)

    def fit_predict(self, X: torch.Tensor) -> torch.Tensor:
        self.fit(X)
        assert self.labels_ is not None
        return self.labels_
