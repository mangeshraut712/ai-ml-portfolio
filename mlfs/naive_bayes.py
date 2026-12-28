"""Gaussian Naive Bayes."""

from __future__ import annotations

import numpy as np

from ._features import check_width


class GaussianNB:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNB":
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("GaussianNB requires finite features")
        y = np.asarray(y).reshape(-1)
        classes = np.unique(y)
        means, variances, priors = {}, {}, {}
        for c in classes:
            Xc = X[y == c]
            # Compute a flat feature as one column, preserving scalar fitted moments.
            if Xc.ndim == 1:
                mean, var = self._moments(Xc[:, None])
                means[c], variances[c] = mean[0], var[0]
            else:
                means[c], variances[c] = self._moments(Xc)
            priors[c] = len(Xc) / len(X)
        # Equal class-conditional terms cancel. Adding a large shared penalty
        # can round away the entire signal from other features or the prior.
        first = classes[0]
        shared = np.ones_like(means[first], dtype=bool)
        for c in classes[1:]:
            shared &= (means[c] == means[first]) & (variances[c] == variances[first])
        self._shared = shared
        self.classes_ = classes
        self.mean_, self.var_, self.priors_ = means, variances, priors
        return self

    @staticmethod
    def _moments(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(over="ignore", invalid="ignore"):
            mean, var = X.mean(axis=0), X.var(axis=0)
            # Summing repeated large values can round the mean away from
            # the sole observed value and create a false class difference.
            constant = np.all(X == X[0], axis=0)
            mean[constant] = X[0, constant]
            var[constant] = 0.0
            # A sum of squares can overflow even when its average fits.
            # Rescale only affected columns by exact powers of two.
            retry = ~np.isfinite(mean) | ~np.isfinite(var)
            if retry.any():
                columns = X[:, retry]
                _, exponent = np.frexp(np.max(np.abs(columns), axis=0))
                scaled = np.ldexp(columns, -exponent)
                mean[retry] = np.ldexp(scaled.mean(axis=0), exponent)
                var[retry] = np.ldexp(scaled.var(axis=0), 2 * exponent)
                if not np.isfinite(var).all() or not np.isfinite(mean).all():
                    raise FloatingPointError("GaussianNB class mean or variance exceeds float range")
        return mean, var + 1e-9

    def _log_gauss(self, x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
        # Standardize before squaring. An extreme distance can overflow for
        # one class while a broader class still has a usable likelihood.
        with np.errstate(over="ignore"):
            z = (x - mean) / np.sqrt(var)
            terms = np.log(2 * np.pi) + np.log(var) + z**2
            return float(-0.5 * np.sum(np.where(self._shared, 0.0, terms)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("GaussianNB requires finite features")
        check_width(X, self._shared.size, flat_batch=True)
        preds = []
        for x in X:
            best_c, best_score = None, -np.inf
            for c in self.classes_:
                score = np.log(self.priors_[c]) + self._log_gauss(
                    x, self.mean_[c], self.var_[c]
                )
                if score > best_score:
                    best_score, best_c = score, c
            if not np.isfinite(best_score):
                raise FloatingPointError("No finite GaussianNB class score for this observation")
            preds.append(best_c)
        return np.asarray(preds)
