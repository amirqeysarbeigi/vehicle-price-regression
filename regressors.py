"""Dense linear estimators with an unpenalized intercept."""

import numpy as np


class CustomLinearRegression:
    def __init__(self, regularization=None, alpha=1.0):
        if regularization not in (None, "ridge", "lasso") or alpha < 0:
            raise ValueError("Invalid penalty")
        self.regularization = regularization
        self.alpha = alpha

    @staticmethod
    def _soft_threshold(x, threshold):
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        xmean = X.mean(axis=0)
        A = X - xmean
        b = y - y.mean()
        if self.regularization is None or self.alpha == 0:
            w = np.linalg.lstsq(A, b, rcond=None)[0]
        elif self.regularization == "ridge":
            w = np.linalg.solve(A.T @ A + self.alpha * np.eye(A.shape[1]), A.T @ b)
        else:
            w = self._lasso_regression(A, b)
        self.coef_ = w
        self.intercept_ = y.mean() - xmean @ w
        return self

    def _lasso_regression(self, X, y):
        # Proximal gradient with acceleration and a first-order convergence check.
        n, d = X.shape
        gram = X.T @ X / n
        rhs = X.T @ y / n
        lipschitz = np.linalg.eigvalsh(gram)[-1]
        w = z = np.zeros(d)
        if lipschitz == 0:
            return w
        t = 1.0
        for _ in range(50000):
            new = self._soft_threshold(
                z - (gram @ z - rhs) / lipschitz, self.alpha / lipschitz
            )
            residual = new - self._soft_threshold(
                new - (gram @ new - rhs) / lipschitz, self.alpha / lipschitz
            )
            if np.max(np.abs(residual)) * lipschitz <= 1e-9 * max(
                1, np.max(np.abs(rhs))
            ):
                return new
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z = new + (t - 1) / tn * (new - w)
            w, t = new, tn
        raise RuntimeError("Lasso did not converge")

    def predict(self, X):
        return X @ self.coef_ + self.intercept_
