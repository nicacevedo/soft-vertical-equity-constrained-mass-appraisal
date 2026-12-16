"""Selection from equal-weight chronological CV means, paper Appendix E.5."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Tolerances:
    min_prb_reduction: float = .10
    constrained_prb_reduction: float = .25
    prediction_tolerance: float = .02
    cod_tolerance: float = .02
    delta_nl_tolerance: float = .10
    median_ratio_tolerance: float = .01

    def __post_init__(self):
        for name, value in vars(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')


PREDICTION = ('r_squared', 'mae', 'mape', 'rmse_log')
NEUTRAL = {'prd':1., 'prb':0., 'mki':1., 'vei':0.}


def _table(cv_results):
    t = cv_results.sort_values('rho').set_index('rho')
    if not t.index.is_unique or 0 not in t.index or not np.isfinite(t.index).all() or (t.index<0).any():
        raise ValueError('Expected one unique row per nonnegative rho, including zero')
    return t


def _relative(value, base):
    if not np.isfinite([value, base]).all() or base < 0:
        return np.nan
    if base == 0:
        return 0.0 if value == 0 else np.inf
    return (value-base)/base


def cost_losses(row, base, t):
    losses = {}
    for name in PREDICTION + ('cod','delta_nl'):
        value, origin = row[name], base[name]
        if name == 'r_squared':
            value, origin = 1-value, 1-origin
        limit = t.prediction_tolerance if name in PREDICTION else t.cod_tolerance if name=='cod' else t.delta_nl_tolerance
        losses[name] = np.maximum(0., _relative(value, origin)) / limit
    losses['median_ratio'] = np.maximum(0., abs(row.median_ratio-1)-abs(base.median_ratio-1))/t.median_ratio_tolerance
    return losses


def prb_reduction(row, base):
    if not np.isfinite([row.prb,base.prb]).all() or base.prb==0:
        return np.nan
    return 1-abs(row.prb)/abs(base.prb)


def find_tolerance_band(cv_results, tolerances=Tolerances()):
    table = _table(cv_results)
    base = table.loc[0]
    points = []
    binding = []
    first_failure = None
    for rho, row in table.iloc[1:].iterrows():
        costs = cost_losses(row,base,tolerances)
        failed = [k for k,v in costs.items() if not np.isfinite(v) or v>1+1e-12]
        if not points:
            if not failed and prb_reduction(row,base)>=tolerances.min_prb_reduction:
                points.append(float(rho))
        elif failed:
            binding, first_failure = failed, float(rho)
            break
        else:
            points.append(float(rho))
    return dict(points=points, lower=points[0] if points else None,
                upper=points[-1] if points else None, binding=binding,
                first_failure=first_failure, upper_established=bool(binding),
                reason=None if points else 'No tested penalty meets entry criteria')


def select_constrained(cv_results, tolerance_band, min_prb_reduction=.25):
    table = _table(cv_results)
    base = table.loc[0]
    return next((rho for rho in tolerance_band['points'] if prb_reduction(table.loc[rho],base)>=min_prb_reduction), None)


def _nash_details(table, band, tolerances):
    base = table.loc[0]
    if not band['points']:
        return None, None, 'No tolerance band'
    if any(not np.isfinite(base[k]) or base[k] == v for k, v in NEUTRAL.items()):
        return None, None, 'Undefined baseline regressivity distance'
    scores = {}
    for rho in band['points']:
        row = table.loc[rho]
        costs = cost_losses(row, base, tolerances)
        reg = np.mean([abs(row[k] - v) / abs(base[k] - v) for k, v in NEUTRAL.items()])
        losses = dict(prediction=float(np.mean([costs[k] for k in PREDICTION])),
                      dispersion=float(costs['cod']), regressivity=float(reg),
                      nonlinear=float(costs['delta_nl']))
        values = np.array(list(losses.values()))
        if np.isfinite(values).all() and (values < 1).all():
            scores[rho] = dict(losses=losses, score=float(np.log1p(-values).sum()))
    if not scores:
        return None, None, 'No candidate has four finite family losses below one'
    choice = max(scores, key=lambda rho: scores[rho]['score'])
    return choice, scores[choice], None


def select_nash(cv_results, tolerance_band, tolerances=Tolerances()):
    return _nash_details(_table(cv_results), tolerance_band, tolerances)[0]


def summarize_cv(fold_metrics):
    """Equal-weight means; do not silently drop a fold with an undefined metric."""
    keys=['objective','rho']
    if fold_metrics.duplicated(keys + ['fold']).any():
        raise ValueError('Duplicate fold metrics')
    folds = set(fold_metrics.fold)
    if any(set(g.fold) != folds for _, g in fold_metrics.groupby(keys)):
        raise ValueError('Each candidate must have the same validation folds')
    columns=[c for c in fold_metrics.select_dtypes('number') if c not in ('fold','rho','n','b','runtime_seconds','realized_iterations')]
    return fold_metrics.groupby(keys, as_index=False)[columns].agg(lambda s: s.mean(skipna=False))


def select_path(path, tolerances=Tolerances()):
    band = find_tolerance_band(path, tolerances)
    table = _table(path)
    constrained = select_constrained(path, band, tolerances.constrained_prb_reduction)
    nash, details, reason = _nash_details(table, band, tolerances)
    return dict(
        **band, constrained=constrained, nash=nash, nash_details=details,
        nash_reason=reason,
        constrained_reason=None if constrained is not None else
        'No band point meets the required PRB reduction',
        zero_baseline_delta_nl=bool(table.loc[0, 'delta_nl'] == 0),
    )
