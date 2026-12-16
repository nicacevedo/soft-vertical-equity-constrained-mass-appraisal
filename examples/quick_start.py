"""Run from the repository root: python examples/quick_start.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from soft_constrained_models.diagnostics import compute_delta_nl
from soft_constrained_models.model import train_lightgbm, predict_lightgbm
from soft_constrained_models.validation import run_temporal_cv, selection_label, show_selections


# Illustrative grid, fixed before model selection; not a recommended rho range.
RHO_GRID = [.05, .1, .15, .2, .25, .35, .5, .75, 1, 1.5, 2, 3, 5, 10]


def make_data(n=14000):
    """Stylized log prices with predictor-dependent unexplained variation."""
    rng = np.random.default_rng(2026)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    # A higher value of x corresponds to greater unexplained price variation.
    # Unlike constant Gaussian noise, this can induce nonlinear residual–price
    # dependence even for a linear conditional mean of log price given x, z.
    sigma = .15 + .45 / (1 + np.exp(-2 * x))
    y = np.exp(12 + .6 * x + .3 * z + sigma * rng.normal(size=n))
    return pd.DataFrame(dict(
        sale_id=np.arange(n),
        sale_date=pd.date_range('2000-01-01', periods=n, freq='h'),
        sale_price=y, x=x, z=z,
    ))


def show_cv_metrics(table, selections):
    """Show both covariance paths side by side and affine scaling separately."""
    metrics = ['prb', 'rmse_log', 'delta_nl']
    native = table.loc[table.objective == 'regression', metrics].iloc[0]
    print('Native regression: ' + ', '.join(
        f'{metric}={native[metric]:.6f}' for metric in metrics
    ))

    direct = table[table.objective == 'mse_cov'].set_index('rho')[metrics]
    surrogate = table[table.objective == 'mse_cov_surrogate'].set_index('rho')[metrics]
    direct.columns = ['Direct PRB', 'Direct RMSE', 'Direct DeltaNL']
    surrogate.columns = ['Surrogate PRB', 'Surrogate RMSE', 'Surrogate DeltaNL']
    comparison = direct.join(surrogate).sort_index()
    print('\nCovariance paths (rho=0: shared custom baseline):')
    print(comparison.to_string(float_format=lambda value: f'{value:.6f}'))

    affine = table.loc[table.objective == 'affine', ['rho', *metrics, 'beta_log']].copy()
    if not affine.empty:
        affine = affine.rename(columns={'rho': 'fraction'})
        root = selections['affine']['root_b']
        affine.insert(1, 'b', 1 + affine.fraction * (root - 1))
        print('\nAffine path (fraction of correction toward CV beta_log=0, not PRB=0):')
        print(affine.to_string(index=False, formatters={'fraction': lambda value: f'{value:.1f}'},
                               float_format=lambda value: f'{value:.6f}'))


def show_held_out_metrics(table, selections):
    # Full-path output can contain two aliases for the same custom origin.
    display = table.loc[~((table.objective == "mse_cov_surrogate") & (table.rho == 0))].copy()
    display["selection"] = [selection_label(row) for row in display.itertuples()]
    display["candidate"] = [
        f"b={row.b:.6f}" if row.objective == "affine" else f"rho={row.rho:g}"
        for row in display.itertuples()
    ]
    columns = ["model_label", "selection", "candidate", "prb", "rmse_log", "delta_nl", "trough_depth"]
    print(display[columns].to_string(index=False, na_rep="Undefined",
                                      float_format=lambda value: f"{value:.6f}"))
    for obj, result in selections.items():
        for rule in ("constrained", "nash"):
            if result[rule] is None:
                reason = result.get("reason") or result.get(f"{rule}_reason") or "No selection"
                print(f"  {obj} / {rule}: Abstain ({reason})")


def show_nonlinearity_example():
    """Known residual patterns, separate from the fitted-model comparison."""
    z = np.linspace(-2, 2, 1000)
    sale_price = np.exp(12 + z)
    noise = .05 * np.random.default_rng(2026).normal(size=len(z))
    print('\nDeltaNL illustration (constructed predictions with shared noise, not fitted models):')
    for name, residual in [('Affine log residual', .1 * z + noise),
                           ('Quadratic log residual', .1 * z**2 + noise)]:
        predicted_price = sale_price * np.exp(residual)
        gap = compute_delta_nl(sale_price, predicted_price)
        print(f'  {name}: {gap:.6f}')


if __name__ == '__main__':
    data = make_data()
    params = dict(
        num_iterations=25, num_leaves=15, learning_rate=.1,
        num_threads=2, deterministic=True, force_col_wise=True, seed=2026,
    )
    result = run_temporal_cv(
        data, target='sale_price', date='sale_date', id_col='sale_id',
        predictors=['x', 'z'], rho_grid=RHO_GRID, num_folds=3,
        params=params, affine=True,
    )
    print('Synthetic demonstration only; not evidence of empirical equity improvement.')
    print('Log prices have predictor-dependent noise; the penalty grid is illustrative.')
    print('RMSE is on the log-price scale. Lower DeltaNL is less detected nonlinear structure.')
    print('Equal numeric penalties need not have equal strength across objectives.')
    print('\nDevelopment CV: all tested candidates (equal-weight fold means)')
    show_cv_metrics(result['cv_summary'], result['selections'])
    print('\nDevelopment CV selections:')
    show_selections(result['cv_summary'], result['selections'])
    print('\nHeld-out evaluation: baselines and selected candidates only')
    show_held_out_metrics(result['test_metrics'], result['selections'])
    show_nonlinearity_example()

    # Independent fit on all synthetic data, for API illustration only.
    weighted = train_lightgbm(
        data[['x', 'z']], data.sale_price, objective='weighted_surrogate',
        mse_cov_rho=.5, **params,
    )
    predictions = predict_lightgbm(weighted, data[['x', 'z']].iloc[:3])
    if predictions.shape != (3,) or not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise RuntimeError('Native weighted prediction smoke check failed')
    print('\nNative weighted Surrogate: prediction smoke check passed (not validation).')
