import numpy as np
from sklearn.neighbors import NearestNeighbors
from quapy.method.base import BaseQuantifier


class FewShotNearestNeighborQuantification(BaseQuantifier):
    """
    Few-shot quantification via nearest-neighbor label transfer.

    The method assigns each item in the sample to quantify to the label of its
    nearest neighbor among the few-shot labeled examples and returns the
    resulting class prevalence vector.
    """

    def __init__(self, metric="euclidean"):
        self.metric = metric

    def fit(self, X, y):
        self.X_train = X
        self.y_train = np.asarray(y)
        self.classes_ = np.unique(self.y_train)

        self.nn_ = NearestNeighbors(n_neighbors=1, metric=self.metric)
        self.nn_.fit(self.X_train)
        return self

    def predict(self, X):
        nn_indices = self.nn_.kneighbors(X, return_distance=False).ravel()
        nn_labels = self.y_train[nn_indices]

        counts = np.array([(nn_labels == c).sum() for c in self.classes_], dtype=float)
        total = counts.sum()
        if total == 0:
            return np.ones(len(self.classes_), dtype=float) / len(self.classes_)
        return counts / total
