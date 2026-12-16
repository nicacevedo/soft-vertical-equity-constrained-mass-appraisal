"""LightGBM native Python callbacks; paper Appendix D.2 (n/2 scaling).

Labels and predictions must be on the same log-price scale. If the caller
centers labels, y_mean must be the mean on that centered scale. Use a fresh
factory for each fitting dataset. No additional case weights are supported.
"""
import numpy as np


def _check(rho, y_mean):
    if not np.isfinite(rho) or rho < 0 or not np.isfinite(y_mean):
        raise ValueError("rho must be finite and nonnegative; y_mean finite")


def make_surrogate_weights(y, rho, y_mean):
    """Fixed weights for log-price squared error (paper Eq. 24)."""
    _check(rho, y_mean)
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not y.size or not np.isfinite(y).all():
        raise ValueError("Expected a nonempty finite vector of log prices")
    w = 1.0 + rho * (y - y_mean)**2
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite surrogate weights")
    return w


def _training_labels(dtrain):
    if dtrain.get_weight() is not None:
        raise ValueError("Additional case weights are not supported")
    y = np.asarray(dtrain.get_label(), dtype=float)
    if y.ndim != 1 or not y.size or not np.isfinite(y).all():
        raise ValueError("Invalid fitting labels")
    return y


def make_objective_mse_cov(rho, y_mean):
    """Direct: exact gradient, diagonal proxy for the coupled Hessian."""
    _check(rho, y_mean)
    def objective(preds, dtrain):
        y_true = _training_labels(dtrain)
        r = np.asarray(preds, dtype=float) - y_true
        if rho == 0:
            return r, np.ones_like(y_true)
        y_centered = y_true - y_mean
        cov_val = np.mean(r * y_centered)
        hess = 1.0 + 0.5 * rho * y_centered**2 / len(y_true)
        grad = r + 0.5 * rho * cov_val * y_centered
        if not np.isfinite(grad).all() or not np.isfinite(hess).all():
            raise ValueError("Nonfinite Direct derivatives")
        return grad, hess

    return objective


def make_objective_mse_cov_surrogate(rho, y_mean):
    """Surrogate: exact derivatives of weighted squared log-price error."""
    _check(rho, y_mean)

    def objective(preds, dtrain):
        y_true = _training_labels(dtrain)
        r = np.asarray(preds, dtype=float) - y_true
        if rho == 0:
            return r, np.ones_like(y_true)
        w = make_surrogate_weights(y_true, rho, y_mean)
        grad = w * r
        if not np.isfinite(grad).all():
            raise ValueError("Nonfinite Surrogate gradient")
        return grad, w

    return objective
