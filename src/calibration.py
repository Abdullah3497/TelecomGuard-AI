"""Probability calibration (Platt scaling).

Class weighting and tree ensembles produce scores that are not true
probabilities. We fit a tiny logistic regression  p_cal = sigmoid(a * logit(p_raw) + b)
on *out-of-fold training predictions only*, so the held-out test set stays untouched.
The mapping is monotonic, so ROC-AUC and the ranking of customers do not change.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Maps raw model probabilities to calibrated churn probabilities."""

    def fit(self, raw_proba, y_true):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000)
        self.lr_.fit(_logit(raw_proba).reshape(-1, 1), np.asarray(y_true))
        return self

    def predict(self, raw_proba):
        return self.lr_.predict_proba(_logit(raw_proba).reshape(-1, 1))[:, 1]


def expected_calibration_error(y_true, proba, n_bins=10):
    """Average |observed rate - mean predicted probability| over equal-width bins."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    bins = np.minimum((proba * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - proba[m].mean())
    return float(ece)
