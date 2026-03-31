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

        # Fit feature map if provided
        if self.feature_map is not None:
            self.feature_map.fit(Xs)
            self.Zs = self._to_dense(self.feature_map.transform(Xs))
        else:
            self.Zs = self._to_dense(Xs)

        return self
    
    def predict(self, X):
        X = self._to_dense(X)
        # Feature transform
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

        W = np.zeros((K, C)) 

        eps = 1e-9
        for ci, c in enumerate(self.classes_):
            mask = (self.ys == c)
            R_c = R_fs[mask] 
            num = R_c.sum(axis=0) 
            den = R_fs.sum(axis=0) + eps 
            W[:, ci] = (num + eps) / (den + C * eps)

        prevalences = gmm.weights_ @ W   # shape [C]

        return prevalences


    @staticmethod
    def _to_dense(X):
        return X.toarray() if hasattr(X, "toarray") else X
