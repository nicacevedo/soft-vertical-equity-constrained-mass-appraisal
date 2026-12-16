"""Dollar-price inputs; formulas and units from Section 2.3 and Appendix A."""
import numpy as np


def _prices(y_true, y_pred):
    p, v = np.asarray(y_true, float), np.asarray(y_pred, float)
    if p.ndim != 1 or p.shape != v.shape or not p.size or not np.isfinite(p).all() or not np.isfinite(v).all() or (p <= 0).any() or (v <= 0).any():
        raise ValueError('Expected aligned positive finite dollar-price vectors')
    return p, v


def _slope(x, y):
    c = x - x.mean()
    denom = np.dot(c, c)
    return float(np.dot(c, y - y.mean()) / denom) if denom > 0 else np.nan


def _vei_groups(proxy, grouping):
    """Rank groups per IAAO 2026 Table E.3.1 and E.5 (R7)."""
    n = len(proxy)
    if grouping not in ('r7', 'equal_count'):
        raise ValueError('VEI grouping must be r7 or equal_count')
    if n < 20:
        return []
    k = 2 if n <= 50 else 4 if n <= 500 else 10
    order = np.argsort(proxy, kind='stable')
    if grouping == 'equal_count':
        # Provisional historical reference convention; exact research parity pending.
        return np.array_split(order, k)
    # R7 floor of the one-based upper rank; integer arithmetic avoids rounding.
    boundaries = [1 + j * (n - 1) // k for j in range(1, k)]
    return np.split(order, boundaries)


def evaluate_predictions(y_true, y_pred, *, vei_grouping='r7'):
    """Price metrics, including the VEI point estimate (not a compliance test)."""
    p, v = _prices(y_true, y_pred)
    r = v / p
    y = np.log(p)
    e = np.log(v) - y
    m = np.median(r)
    wmean = v.sum() / p.sum()
    proxy = 0.5 * (p + v / m)
    # Paper's MKI ordering: sale price ascending, prediction descending on ties.
    order = np.lexsort((-v, p))
    q = (np.arange(len(p)) + 0.5) / len(p)
    gini = 2 * np.dot(p[order], q) / p.sum() - 1
    concentration = 2 * np.dot(v[order], q) / v.sum() - 1
    groups = _vei_groups(proxy, vei_grouping)
    vei = np.nan
    if groups and min(map(len, groups)) >= 10:
        vei = 100 * (np.median(r[groups[-1]]) - np.median(r[groups[0]])) / m
    ss = np.sum((p - p.mean())**2)
    return dict(r_squared=1 - np.sum((v - p)**2) / ss if ss > 0 else np.nan,
                mae=np.mean(abs(v-p)), mape=100*np.mean(abs(r-1)),
                rmse_log=np.sqrt(np.mean(e**2)), median_ratio=m,
                mean_ratio=r.mean(), weighted_mean_ratio=wmean,
                cod=100*np.mean(abs(r-m))/m,
                cov=100*np.std(r, ddof=1)/r.mean() if len(r)>1 else np.nan,
                prd=r.mean()/wmean, prb=_slope(np.log2(proxy / np.median(proxy)), (r-m)/m),
                mki=concentration/gini if np.ptp(p)>0 and gini>0 else np.nan,
                vei=vei, beta_log=_slope(y,e))
