"""Appendix E.5 descriptive screen: pending recovery of original event code.

The earlier reference approximation could report unsupported regime changes.
Until the executed research detector is available, abstain explicitly.
Tolerance bands and constrained/Nash selection do not use this function.
"""


def find_change_point_region(fold_metrics, objective):
    """Report unavailability rather than infer an unverified region."""
    if objective not in ("mse_cov", "mse_cov_surrogate"):
        raise ValueError("Unknown covariance objective")
    return {
        "region": None,
        "reason": "Original research change-point detector not recovered",
    }
