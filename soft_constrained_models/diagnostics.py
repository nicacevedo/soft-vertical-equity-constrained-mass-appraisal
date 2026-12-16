"""Paper-v6 identifier-based nonlinear gap and ratio profiles."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import SplineTransformer

from .metrics import _prices

DELTA_NL_PROTOCOL = "paper_v6_delta_nl_v1"


def identifier_fold_assignment(row_ids):
    """Historical five-fold assignment; duplicate source IDs stay together."""
    return np.array([
        int(hashlib.sha256(f"{DELTA_NL_PROTOCOL}|{rid}".encode("utf-8"))
            .hexdigest()[:16], 16) % 5
        for rid in row_ids
    ], dtype=np.int32)


class DeltaNL:
    """Cross-fit affine and spline residual regressions on a fixed sample.

    Uses the September 2026 research protocol. Pass stable original sale IDs;
    omitted IDs are positional and suitable only for fixed-order examples.
    Repeated IDs are allowed for bootstrap copies. Undefined samples return NaN.
    Spline designs are reused, but regression heads use the original solver.
    """

    def __init__(self, y_true, row_ids=None):
        p, _ = _prices(y_true, y_true)
        self.y = np.log(p)
        ids = np.arange(len(p)) if row_ids is None else np.asarray(row_ids)
        if ids.shape != self.y.shape or pd.isna(ids).any():
            raise ValueError("Expected aligned, nonmissing diagnostic IDs")
        self.fold_ids = identifier_fold_assignment(ids)
        self.folds = []
        sd = self.y.std()
        if sd == 0:
            return
        z = ((self.y - self.y.mean()) / sd)[:, None]
        for fold in range(5):
            train = self.fold_ids != fold
            test = ~train
            if not train.any() or not test.any() or len(np.unique(z[train])) < 2:
                self.folds = []
                return
            spline = SplineTransformer(
                n_knots=8, degree=3, knots="quantile", include_bias=False,
                extrapolation="constant",
            )
            try:
                a = spline.fit_transform(z[train])
                b = spline.transform(z[test])
            except ValueError:
                self.folds = []
                return
            self.folds.append((train, test, z[train], z[test], a, b))

    def __call__(self, y_pred):
        v = np.asarray(y_pred, float)
        if v.shape != self.y.shape or not np.isfinite(v).all() or (v <= 0).any():
            raise ValueError("Invalid predictions for the fixed diagnostic sample")
        e = np.log(v) - self.y
        var_e = e.var()
        if not self.folds or not np.isfinite(var_e) or var_e == 0:
            return np.nan
        affine = np.empty_like(e)
        spline = np.empty_like(e)
        for train, test, za, zb, a, b in self.folds:
            affine[test] = LinearRegression().fit(za, e[train]).predict(zb)
            spline[test] = LinearRegression().fit(a, e[train]).predict(b)
        return max(0.0, (np.mean((e - affine)**2) - np.mean((e - spline)**2)) / var_e)


def compute_delta_nl(y_true, y_pred, row_ids=None):
    return DeltaNL(y_true, row_ids)(y_pred)


def compute_ratio_profile(y_true, y_pred, num_bins=30):
    p, v = _prices(y_true, y_pred)
    r = v/p
    groups = np.array_split(np.argsort(p, kind='stable'), min(num_bins, len(p)))
    return pd.DataFrame([dict(bin=i+1, n=len(g), sale_price=np.median(p[g]), median_ratio=np.median(r[g]), q1=np.quantile(r[g], .25), q3=np.quantile(r[g], .75)) for i,g in enumerate(groups)])


def compute_trough_depth(ratio_profile):
    r = ratio_profile['median_ratio'].to_numpy()
    return max([0.0] + [min(max(r[:i]), max(r[i+1:]))-r[i] for i in range(1,len(r)-1)])


def plot_ratio_profiles(profiles, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    for name, table in profiles.items():
        ax.plot(table.sale_price, table.median_ratio, label=name)
    ax.axhline(1, color='gray', linestyle='--')
    ax.set(xscale='log', xlabel='Sale price', ylabel='Median valuation ratio')
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
