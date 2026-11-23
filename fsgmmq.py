import numpy as np
from sklearn.mixture import GaussianMixture
from quapy.method.base import BaseQuantifier

class FewShotGaussianMixtureModel(BaseQuantifier):
    """
    Few-shot quantification via Gaussian Mixtures.

    - fit(Xs, ys): store the few labeled examples + feature map
    - quantify(X_test): fit a GMM on X_test only, then map components to classes
    """

    def __init__(self, n_components=10, covariance_type='diag',
                 feature_map=None, random_state=0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.feature_map = feature_map
        self.random_state = random_state

    def fit(self, Xs, ys):
        """Store labeled few-shot samples."""
        self.classes_ = np.unique(ys)
        self.Xs = Xs
        self.ys = ys

        if self.feature_map is not None:
            self.feature_map.fit(Xs)
            self.Zs = self._to_dense(self.feature_map.transform(Xs))
        else:
            self.Zs = self._to_dense(Xs)

        return self
    
    def predict(self, X):
        X = self._to_dense(X)
        if self.feature_map is not None:
            Z = self._to_dense(self.feature_map.transform(X))
        else:
            Z = X

        Za = np.vstack((Z,self.Zs))
        # Fit GMM on TEST SET only
        gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            random_state=self.random_state,
            init_params="k-means++"
        )
        gmm.fit(Za)

        # Responsibilities of labeled few-shot examples
        R_fs = gmm.predict_proba(self.Zs)   # [n_shots, K]

        # Compute soft class-posteriors for each component
        K = self.n_components
        C = len(self.classes_)

        W = self._component_class_weights(R_fs, self.ys, self.classes_)

        prevalences = gmm.weights_ @ W   # shape [C]
        prevalences = np.maximum(prevalences, 0.0)
        total = float(prevalences.sum())
        if not np.isfinite(total) or total <= 0.0:
            return np.full(C, 1.0 / C)
        return prevalences / total

    @staticmethod
    def _component_class_weights(responsibilities, labels, classes, eps=1e-9):
        """Map mixture components to a valid class simplex.

        A component can receive zero responsibility from every labeled example.
        In that case additive smoothing assigns it uniformly across classes.
        """
        responsibilities = np.asarray(responsibilities, dtype=float)
        labels = np.asarray(labels)
        classes = np.asarray(classes)
        denominator = responsibilities.sum(axis=0)
        weights = np.zeros((responsibilities.shape[1], len(classes)))
        for class_index, class_label in enumerate(classes):
            numerator = responsibilities[labels == class_label].sum(axis=0)
            weights[:, class_index] = (
                (numerator + eps) / (denominator + len(classes) * eps)
            )
        return weights


    @staticmethod
    def _to_dense(X):
        return X.toarray() if hasattr(X, "toarray") else X
