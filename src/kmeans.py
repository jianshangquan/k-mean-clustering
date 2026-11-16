"""K-means with plain Python lists (no NumPy / PyTorch).

Think of each point as a JS array of numbers:
  point = [x0, x1]                 // 2 features
  points = [[x0, x1], [x0, x1], ...]

Algorithm (Lloyd):
  1) pick starting centroids
  2) assign every point to nearest centroid
  3) move each centroid to the mean of its points
  4) repeat until movement < tolerance (or hit maxIterations)
"""

from __future__ import annotations

import math
import random


class KMeans:
    """Like a JS class: `new KMeans({ nClusters: 4 })` then `.fit(points)`."""

    def __init__(
        self,
        n_clusters: int,
        max_iterations: int = 100,
        tolerance: float = 1e-4,
        seed: int | None = 42,
    ) -> None:
        # constructor args (like JS constructor(options))
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")

        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.seed = seed

        # filled after fit() — like instance fields set later
        self.centroids: list[list[float]] | None = None
        self.labels_: list[int] | None = None
        self.inertia_: float | None = None
        self.n_iterations_: int = 0
        self.history_: list[float] = []

    def _copy_point(self, point: list[float]) -> list[float]:
        # JS: point.slice()  — copy so later edits don't mutate the original
        return point[:]

    def _init_centroids(self, points: list[list[float]]) -> list[list[float]]:
        """Pick n_clusters random points as starting centroids.

        JS idea:
          const idxs = [...Array(points.length).keys()];
          shuffle(idxs);
          return idxs.slice(0, nClusters).map(i => points[i].slice());
        """
        rng = random.Random(self.seed)
        indices = list(range(len(points)))
        rng.shuffle(indices)  # JS: Fisher–Yates shuffle

        centroids: list[list[float]] = []
        for i in range(self.n_clusters):
            centroids.append(self._copy_point(points[indices[i]]))
        return centroids

    def _squared_distance(self, point_a: list[float], point_b: list[float]) -> float:
        """(a0-b0)^2 + (a1-b1)^2 + ...

        JS:
          let sum = 0;
          for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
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
        """For each point, choose the closest centroid index.

        Returns:
          labels  — like JS: number[]  (one cluster id per point)
          inertia — total squared error (sum of distance-to-assigned-centroid)
        """
        labels: list[int] = []
        inertia = 0.0

        for point in points:
            # distances to every centroid (JS: centroids.map(c => dist(point, c)))
            best_label = 0
            best_distance = self._squared_distance(point, centroids[0])

            for cluster_idx in range(1, len(centroids)):
                distance = self._squared_distance(point, centroids[cluster_idx])
                if distance < best_distance:
                    best_distance = distance
                    best_label = cluster_idx

            labels.append(best_label)
            inertia += best_distance

        return labels, inertia

    def _update_centroids(
        self,
        points: list[list[float]],
        labels: list[int],
        old_centroids: list[list[float]],
    ) -> list[list[float]]:
        """New centroid = average of points assigned to that cluster.

        JS idea:
          members = points.filter((_, i) => labels[i] === clusterIdx)
          mean = members[0].map((_, dim) =>
            members.reduce((s, p) => s + p[dim], 0) / members.length
          )
        """
        n_features = len(points[0])
        new_centroids: list[list[float]] = []

        for cluster_idx in range(self.n_clusters):
            # collect members of this cluster
            members: list[list[float]] = []
            for i in range(len(points)):
                if labels[i] == cluster_idx:
                    members.append(points[i])

            if len(members) == 0:
                # empty cluster -> keep old centroid (don't crash)
                new_centroids.append(self._copy_point(old_centroids[cluster_idx]))
                continue

            # mean per feature dimension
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
        """Largest Euclidean move among all centroids (L2)."""
        max_shift = 0.0
        for i in range(len(old_centroids)):
            # reuse squared distance, then sqrt -> real distance
            shift = math.sqrt(
                self._squared_distance(old_centroids[i], new_centroids[i])
            )
            if shift > max_shift:
                max_shift = shift
        return max_shift

    def fit(self, points: list[list[float]]) -> "KMeans":
        """Train on points. Mutates this instance (like fitting a model in JS ML libs)."""
        if points is None or len(points) == 0:
            raise ValueError("points must be a non-empty array")

        n_features = len(points[0])
        for point in points:
            if len(point) != n_features:
                raise ValueError("all points must have the same number of features")

        if len(points) < self.n_clusters:
            raise ValueError("Need at least n_clusters samples")

        # clone to float lists (JS: points.map(p => p.map(Number)))
        clean_points: list[list[float]] = []
        for point in points:
            clean_points.append([float(value) for value in point])

        centroids = self._init_centroids(clean_points)
        self.history_ = []

        labels: list[int] = []
        inertia = 0.0

        for iteration in range(1, self.max_iterations + 1):
            # 1) assign
            labels, inertia = self._assign_labels(clean_points, centroids)
            # 2) update
            new_centroids = self._update_centroids(clean_points, labels, centroids)
            # 3) check movement
            shift = self._max_centroid_shift(centroids, new_centroids)
            self.history_.append(inertia)

            centroids = new_centroids
            self.n_iterations_ = iteration

            if shift < self.tolerance:
                break  # converged

        self.centroids = centroids
        self.labels_ = labels
        self.inertia_ = float(inertia)
        return self  # allow chaining: model.fit(points).predict(points)

    def predict(self, points: list[list[float]]) -> list[int]:
        """Assign labels with frozen centroids (no more updates)."""
        if self.centroids is None:
            raise RuntimeError("Call fit() before predict()")

        clean_points: list[list[float]] = []
        for point in points:
            clean_points.append([float(value) for value in point])

        labels, _inertia = self._assign_labels(clean_points, self.centroids)
        return labels

    def fit_predict(self, points: list[list[float]]) -> list[int]:
        """fit() then return labels_ (JS: model.fit(X).labels)."""
        self.fit(points)
        if self.labels_ is None:
            raise RuntimeError("fit() did not produce labels")
        return self.labels_
