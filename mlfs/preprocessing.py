"""Feature scaling."""

from __future__ import annotations

import numpy as np


class StandardScaler:
    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        # Work in powers of two so summing large offsets and squaring tiny
        # deviations cannot overflow or underflow at ordinary sample sizes.
        _, exponent = np.frexp(np.max(np.abs(X), axis=0))
        scaled = np.ldexp(X, -exponent)
        center = scaled.mean(axis=0)
        residual = scaled - center
        # A mean between adjacent floats cannot be stored in one number.
        correction = residual.mean(axis=0)
        spread = residual.std(axis=0)
        constant = np.all(X == X[0], axis=0)
        self.mean_ = np.where(constant, X[0], np.ldexp(center, exponent))
        self.scale_ = np.where(constant, 1.0, np.ldexp(spread, exponent))
        self._exponent = np.where(constant, 0, exponent)
        self._center = np.where(constant, X[0], center)
        self._correction = np.where(constant, 0.0, correction)
        self._spread = np.where(constant, 1.0, spread)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        scaled = np.ldexp(np.asarray(X, dtype=float), -self._exponent)
        return (scaled - self._center - self._correction) / self._spread

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class MinMaxScaler:
    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        self.range_ = self.max_ - self.min_
        self.range_[self.range_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.min_) / self.range_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
