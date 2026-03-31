import numpy as np
import scipy.sparse as sp
from quapy.method.base import BaseQuantifier

class FewShotClassGaussianPriorEMQuantifier(BaseQuantifier):
    def __init__(self, feature_map=None,
                 var_shrink=0.0, 
                 min_var=1e-4,
                 dirichlet_alpha=2.0,
                 mean_shrinkage=0.0, 
                 max_iter=200, 
                 tol=1e-6,
                 init_from_fewshot=True,
                 n_restarts=3,
                 random_state=0):
        self.feature_map = feature_map
        self.var_shrink = var_shrink
        self.min_var = min_var
        self.dirichlet_alpha = dirichlet_alpha
        self.mean_shrinkage = mean_shrinkage
        self.max_iter = max_iter
        self.tol = tol
        self.init_from_fewshot = init_from_fewshot
        self.n_restarts = n_restarts
        self.random_state = random_state
        self.rng_ = np.random.RandomState(random_state)

    def fit(self, Xs, ys):
        self.classes_ = np.unique(ys)
        self.Xs_ = Xs
        self.ys_ = np.array(ys)

        if self.feature_map is not None:
            self.feature_map.fit(self.Xs_)
            Zs = self.feature_map.transform(self.Xs_)
        else:
            Zs = self.Xs_

        # Class means from few-shot
        means = []
        for c in self.classes_:
            Zc = Zs[self.ys_ == c]
            mu_c = self._as_1d_array(Zc.mean(axis=0))
            means.append(mu_c)
        self.means_fs_ = np.vstack(means)

        # Few-shot prior init
        counts = np.array([(self.ys_ == c).sum() for c in self.classes_], dtype=float)
        self.pi0_ = counts / counts.sum() if counts.sum() > 0 else np.ones(len(self.classes_))/len(self.classes_)
        return self
    
    def predict(self, X):
        if self.feature_map is not None:
            Z = self.feature_map.transform(X)
        else:
            Z = X

        n, d = Z.shape
        C = len(self.classes_)

        # Unlabeled global mean for mean shrinkage
        global_mean = self._as_1d_array(Z.mean(axis=0))[None, :]
        means = (1 - self.mean_shrinkage) * self.means_fs_ + self.mean_shrinkage * global_mean

        # Shared diag covariance from unlabeled set
        var = self._column_var(Z)
        var = np.maximum(var, self.min_var)
        if self.var_shrink > 0:
            med = np.median(var)
            var = (1 - self.var_shrink) * var + self.var_shrink * med
        inv_var = 1.0 / var
        log_norm_const = -0.5 * (d * np.log(2*np.pi) + np.log(var).sum())

        # Precompute log p(x|c)
        log_px_c_base = np.empty((n, C), dtype=float)
        for ci in range(C):
            mu = means[ci]
            quad = self._quadratic_diag(Z, inv_var, mu)
            log_px_c_base[:, ci] = log_norm_const - 0.5 * quad

        alpha = self.dirichlet_alpha
        pis = []
        for r in range(max(1, self.n_restarts)):
            if self.init_from_fewshot:
                pi = self.pi0_.copy()
            else:
                pi = np.ones(C) / C
            jitter = self.rng_.dirichlet(np.ones(C)) * 0.01
            pi = (pi + jitter) / (pi + jitter).sum()

            # EM over priors with Dirichlet MAP
            for _ in range(self.max_iter):
                # E-step
                log_joint = log_px_c_base + np.log(pi + 1e-12)
                m = log_joint.max(axis=1, keepdims=True)
                post = np.exp(log_joint - m)
                post /= post.sum(axis=1, keepdims=True)

                # M-step (MAP with Dirichlet prior)
                if alpha is None:
                    pi_new = post.mean(axis=0)
                else:
                    alpha_vec = np.full(C, alpha, dtype=float) if np.isscalar(alpha) else np.asarray(alpha, float)
                    counts = post.sum(axis=0)
                    pi_new = (counts + (alpha_vec - 1.0)) / (n + (alpha_vec.sum() - C))
                    # Ensure positivity and normalization
                    pi_new = np.maximum(pi_new, 1e-12)
                    pi_new /= pi_new.sum()

                if np.linalg.norm(pi_new - pi, 1) < self.tol:
                    pi = pi_new
                    break
                pi = pi_new

            pis.append(pi)

        return np.mean(np.vstack(pis), axis=0)

    @staticmethod
    def _as_1d_array(x):
        return np.asarray(x).ravel()

    @staticmethod
    def _column_var(Z):
        if sp.issparse(Z):
            mean = np.asarray(Z.mean(axis=0)).ravel()
            mean_sq = np.asarray(Z.power(2).mean(axis=0)).ravel()
            return mean_sq - mean * mean
        return np.var(Z, axis=0)

    @staticmethod
    def _quadratic_diag(Z, inv_var, mu):
        if sp.issparse(Z):
            z2_term = np.asarray(Z.power(2).dot(inv_var)).ravel()
            cross_term = np.asarray(Z.dot(mu * inv_var)).ravel()
            mu_term = float((mu * mu * inv_var).sum())
            return z2_term - 2.0 * cross_term + mu_term

        diff = Z - mu
        return np.sum(diff * diff * inv_var, axis=1)