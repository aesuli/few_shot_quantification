import numpy as np
from quapy.method.base import BaseQuantifier

try:
    from scipy import sparse as sp
except Exception:
    sp = None

def simplex_project(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(u)+1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1) / (rho + 1.0)
    w = np.maximum(v - theta, 0)
    return w


class IdentityFeatureMap:
    def fit(self, X): return self
    def transform(self, X): return X  # identity


class FewShotMomentMatching(BaseQuantifier):
    def __init__(self, feature_map=None, shrinkage=0.0, classes_=None):
        self.feature_map = feature_map or IdentityFeatureMap()
        self.shrinkage = shrinkage
        self.classes_ = classes_
    
    def fit(self, Xs, ys):
        self.classes_ = np.unique(ys) if self.classes_ is None else self.classes_

        if self.feature_map is not None:
            self.feature_map.fit(Xs)
            Zs = self.feature_map.transform(Xs)
        else:
            Zs = Xs

        mus = []
        for c in self.classes_:
            zc = Zs[ys == c]
            mu_c = self._mean_vector(zc)
            mus.append(mu_c)

        self.M = np.vstack(mus)
        M_mean_vec = np.array(self.M.mean(axis=0)).ravel()
        self.M_mean = M_mean_vec.reshape(1, -1)

        return self

    def predict(self, X):
        if self.feature_map is not None:
            Z = self.feature_map.transform(X)
        else:
            Z = X
        
        mu_test = self._mean_vector(Z)
        M = (1 - self.shrinkage) * self.M + self.shrinkage * self.M_mean
        A = M @ M.T 
        b = M @ mu_test
        try:
            pi_unconstrained = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            pi_unconstrained = np.linalg.lstsq(A, b, rcond=None)[0]

        if not np.all(np.isfinite(pi_unconstrained)):
            pi_unconstrained = np.ones(M.shape[0], dtype=float) / M.shape[0]
        pi = simplex_project(pi_unconstrained)
        return pi
    
    @staticmethod
    def _mean_vector(X):
        if sp is not None and sp.issparse(X):
            return np.asarray(X.mean(axis=0)).ravel()
        return np.asarray(np.mean(X, axis=0)).ravel()

