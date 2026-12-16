"""Small, out-of-time end-to-end tests with local input and outputs."""
import numpy as np
import pandas as pd
import pytest
import yaml

from examples.quick_start import make_data
from run_temporal_cv import run_config


@pytest.mark.parametrize('suffix, full_test_path', [('csv', False), ('csv', True), ('parquet', False)])
def test_runner(tmp_path, suffix, full_test_path):
    if suffix == 'parquet':
        pytest.importorskip('pyarrow')
    data = make_data(8000)
    paths = {}
    for name, block in [('path', data.iloc[:6000]), ('test_path', data.iloc[6000:7000]),
                        ('forward_path', data.iloc[7000:])]:
        # Ensure distinct calendar dates across the explicit splits.
        block = block.copy()
        offset = {'path': 0, 'test_path': 1, 'forward_path': 2}[name]
        block['sale_date'] += pd.Timedelta(days=offset)
        path = tmp_path / f'{name}.{suffix}'
        getattr(block, f'to_{suffix}')(path, index=False)
        paths[name] = str(path)
    out = tmp_path / 'output'
    config = dict(
        input=dict(**paths, target='sale_price', date='sale_date', sale_id='sale_id', predictors=['x', 'z']),
        model=dict(log_sale_price=True, hyperparameter=dict(default=dict(num_iterations=3, num_threads=2))),
        cv=dict(num_folds=2, split_prop=.9),
        selection=dict(rho_grid=[.1,.5], affine=True, bootstrap_replicates=1, full_test_path=full_test_path),
        output=str(out),
    )
    file = tmp_path / 'config.yaml'
    file.write_text(yaml.safe_dump(config))
    result = run_config(file)
    assert not set(result['cv_predictions'].sale_id) & set(result['test_predictions'].sale_id)
    assert not set(result['test_predictions'].sale_id) & set(result['forward_predictions'].sale_id)
    for name in ['cv_splits.csv','test_ratio_profiles.csv','forward_ratio_profiles.csv',
                 'run_metadata.json','cv_cost_losses.csv','bootstrap.csv','figures/test_ratio_profiles.png']:
        assert (out/name).is_file()
    from soft_constrained_models.validation import evaluate_stored_predictions
    file = out / 'cv_predictions.parquet'
    predictions = pd.read_parquet(file) if file.exists() else pd.read_csv(out / 'cv_predictions.csv')
    assert predictions.loc[predictions.objective == 'affine', 'rho'].isna().all()
    assert len(evaluate_stored_predictions(predictions)) == len(result['cv_metrics'])
    assert np.isfinite(result['test_metrics'].mae).all()

    keys = ['objective', 'rho', 'model_label', 'selected_constrained', 'selected_nash']
    pd.testing.assert_frame_equal(result['test_metrics'][keys], result['forward_metrics'][keys])
    for sample in ('test', 'forward'):
        metrics = result[f'{sample}_metrics']
        exported = pd.read_csv(out / f'{sample}_metrics.csv')
        for rule in ('constrained', 'nash'):
            expected = {(obj, choice[rule]) for obj, choice in result['selections'].items()
                        if choice[rule] is not None}
            observed = set(metrics.loc[metrics[f'selected_{rule}'], ['objective', 'rho']]
                           .itertuples(index=False, name=None))
            assert observed == expected
            assert exported[f'selected_{rule}'].tolist() == metrics[f'selected_{rule}'].tolist()
        assert not metrics.duplicated(['objective', 'rho']).any()
        baseline = metrics.loc[metrics.model_label == 'Shared custom baseline']
        assert len(baseline) == (2 if full_test_path else 1)
        assert not baseline[['selected_constrained', 'selected_nash']].to_numpy().any()
        if full_test_path:
            assert set(metrics.loc[metrics.objective == 'mse_cov_surrogate', 'rho']) == {0, .1, .5}
        else:
            positive = metrics.rho > 0
            assert metrics.loc[positive, ['selected_constrained', 'selected_nash']].any(axis=1).all()
        profiles = pd.read_csv(out / f'{sample}_ratio_profiles.csv')
        assert set(profiles.model_label) == set(metrics.model_label)
        groups = list(profiles.groupby(['objective', 'rho', 'affine_fraction'], dropna=False))
        for _, group in groups[1:]:
            pd.testing.assert_frame_equal(group[['bin','n','sale_price']].reset_index(drop=True),
                                          groups[0][1][['bin','n','sale_price']].reset_index(drop=True))
    assert (out / 'figures/regularization_paths.png').stat().st_size > 0
