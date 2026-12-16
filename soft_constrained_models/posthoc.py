"""Centered-spread rescaling, Section 4.3 and Appendix E.6."""
import numpy as np


def affine_rescale(y_pred, y_mean, b):
    if not np.isfinite(b) or b <= 0 or not np.isfinite(y_mean):
        raise ValueError('Expected finite positive scale and finite training mean')
    y_pred = np.asarray(y_pred, float)
    return y_pred.copy() if b == 1 else y_mean + b * (y_pred-y_mean)


def calibrate_affine_scale(beta_log, target_beta=0.0):
    beta_log = np.asarray(beta_log, float)
    denom = 1 + beta_log.mean()
    if not np.isfinite(denom) or denom == 0:
        raise ValueError('Undefined slope calibration')
    b = (1 + target_beta) / denom
    if not np.isfinite(b) or b <= 0:
        raise ValueError('No positive finite affine scale')
    return float(b)
