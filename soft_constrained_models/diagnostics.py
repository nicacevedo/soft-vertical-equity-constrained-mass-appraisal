"""Nonlinear gap, Eq. 33, and equal-count ratio profiles."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer
from .metrics import _prices


class DeltaNL:
    """Reusable cross-fit design for a fixed evaluation sample and row order.

    Spline conventions not specified in the paper: sklearn quantile knots,
    constant extrapolation, intercept in both regressions, shuffled seed 2026.
    Eq. 32 is nonnegative in the population. Eq. 33 truncates negative
    held-out MSE differences because the spline may generalize worse.
    The original executed code is needed to confirm exact numerical parity.
    """
    def __init__(self, y_true, seed=2026):
        p, _ = _prices(y_true, y_true)
        self.y = np.log(p)
        self.folds = []
        if len(p) < 15 or np.std(self.y) == 0:
            return
        z = ((self.y - self.y.mean()) / self.y.std())[:, None]
        for train, test in KFold(5, shuffle=True, random_state=seed).split(z):
            if len(np.unique(z[train])) < 8:
                self.folds = []
                return
            spline = SplineTransformer(n_knots=8, degree=3, knots='quantile', include_bias=False, extrapolation='constant')
            a, b = spline.fit_transform(z[train]), spline.transform(z[test])
            affine_train = np.column_stack([np.ones(len(train)), z[train]])
            affine_test = np.column_stack([np.ones(len(test)), z[test]])
            spline_train = np.column_stack([np.ones(len(train)), a])
            spline_test = np.column_stack([np.ones(len(test)), b])
            self.folds.append((train, test, np.linalg.pinv(affine_train), affine_test,
                               np.linalg.pinv(spline_train), spline_test))

    def __call__(self, y_pred):
        v = np.asarray(y_pred, float)
        if v.shape != self.y.shape or not np.isfinite(v).all() or (v <= 0).any():
            raise ValueError('Invalid predictions for the fixed diagnostic sample')
        e = np.log(v) - self.y
        if not self.folds or e.var() == 0:
            return np.nan
        ss_aff = ss_spl = 0.0
        for train, test, pa, a, ps, s in self.folds:
            ss_aff += np.sum((e[test] - a @ (pa @ e[train]))**2)
            ss_spl += np.sum((e[test] - s @ (ps @ e[train]))**2)
        return max(0.0, (ss_aff - ss_spl) / len(e) / e.var())


def compute_delta_nl(y_true, y_pred):
    return DeltaNL(y_true)(y_pred)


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
