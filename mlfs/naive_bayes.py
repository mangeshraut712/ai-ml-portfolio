"""Gaussian Naive Bayes."""

from __future__ import annotations

import numpy as np


class GaussianNB:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNB":
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("GaussianNB requires finite features")
        y = np.asarray(y).reshape(-1)
        self.classes_ = np.unique(y)
        self.mean_ = {}
        self.var_ = {}
        self.priors_ = {}
        for c in self.classes_:
            Xc = X[y == c]
            self.mean_[c] = Xc.mean(axis=0)
            self.var_[c] = Xc.var(axis=0) + 1e-9
            self.priors_[c] = len(Xc) / len(X)
        return self

    def _log_gauss(self, x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
        # Standardize before squaring. An extreme distance can overflow for
        # one class while a broader class still has a usable likelihood.
        with np.errstate(over="ignore"):
            z = (x - mean) / np.sqrt(var)
            return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(var) + z**2))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("GaussianNB requires finite features")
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
