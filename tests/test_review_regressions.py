"""Regression tests for issues discovered in the pre-merge review."""
import numpy as np
import pandas as pd
import pytest

from soft_constrained_models.metrics import _vei_groups, evaluate_predictions
from soft_constrained_models.model import train_lightgbm
from soft_constrained_models.objectives import (
    make_objective_mse_cov, make_objective_mse_cov_surrogate,
)
from soft_constrained_models.selection import select_path
from soft_constrained_models.validation import (
    _features, _split_index, chronological_split, temporal_folds,
    evaluate_stored_predictions,
)
from test_selection import path


@pytest.mark.parametrize('n, counts', [
    (19, []), (20, [10, 10]), (21, [11, 10]), (50, [25, 25]),
    (54, [14, 13, 13, 14]), (500, [125] * 4), (501, [51] + [50] * 9),
])
def test_vei_rank_groups(n, counts):
    p = np.arange(1., n + 1) * 100
    assert [len(g) for g in _vei_groups(p, 'r7')] == counts
    assert np.isnan(evaluate_predictions(p, p)['vei']) if n < 20 else evaluate_predictions(p, p)['vei'] == 0


def test_vei_known_answer():
    p = np.arange(1., 55) * 100
    ratios = np.linspace(1.3, .7, len(p))
    expected = 100 * (np.median(ratios[-14:]) - np.median(ratios[:14])) / np.median(ratios)
    assert evaluate_predictions(p, p * ratios)['vei'] == pytest.approx(expected)


@pytest.mark.parametrize('alias', ['n_iter', 'max_iter', 'nrounds', 'early_stopping', 'n_iter_no_change', 'application'])
def test_fixed_fit_aliases(alias):
    with pytest.raises(ValueError, match='Unsupported fixed-fit'):
        train_lightgbm(np.ones((20, 2)), np.full(20, 100.), **{alias: 1})


def test_strict_calendar_dates():
    d = pd.DataFrame({'id': range(100), 'date': pd.date_range('2020-01-01', periods=100, freq='h')})
    train, valid = chronological_split(d, 'date', 'id')
    assert train.date.max().normalize() < valid.date.min().normalize()
    for train, valid in temporal_folds(d, 'date', 2):
        assert train.date.max().normalize() < valid.date.min().normalize()
    with pytest.raises(ValueError, match='strictly separated'):
        chronological_split(d.assign(date='2020-01-01'), 'date', 'id')


def test_published_counts():
    for n_train, n_val in [(46888,5209),(100776,11197),(151187,16798),
                           (200908,22323),(252486,28053),(298022,33113),(310147,34460)]:
        data = pd.DataFrame(index=range(n_train + n_val))
        assert _split_index(data, 'unused', .9, False) == n_train


def test_explicit_split_manifest():
    data = pd.DataFrame({'id': range(8), 'date': pd.date_range('2020-01-01', periods=8)})
    manifest = pd.DataFrame({'fold': [1]*4 + [2]*6, 'sale_id': list(range(4))+list(range(6)),
                             'role': ['train']*3+['validation']+['train']*5+['validation']})
    folds = list(temporal_folds(data, 'date', 2, split_manifest=manifest, id_col='id'))
    assert folds[0][1].id.tolist() == [3]
    assert folds[1][1].id.tolist() == [5]
    with pytest.raises(ValueError, match='Invalid split manifest'):
        list(temporal_folds(data, 'date', 2, split_manifest=pd.concat([manifest,manifest.iloc[:1]]), id_col='id'))


@pytest.mark.parametrize('categorical_input', [False, True])
def test_categories_fit_only(categorical_input):
    values = ['a', 'b', 'c', 'a', None]
    data = pd.DataFrame({'x': pd.Categorical(values) if categorical_input else values})
    train, valid = _features(data.iloc[:2], data.iloc[2:], ['x'], ['x'])
    assert list(train.x.cat.categories) == ['a', 'b']
    assert list(valid.x.cat.categories) == ['a', 'b']
    assert valid.x.isna().tolist() == [True, False, True]
    assert valid.x.iloc[1] == 'a'


def test_external_baseline_mismatch():
    a = pd.DataFrame({'sale_id':range(30), 'fold':1, 'objective':'mse_cov', 'rho':0,
                      'y_true':np.arange(1.,31.), 'y_pred':np.arange(1.,31.)})
    b = a.assign(objective='mse_cov_surrogate', y_pred=a.y_pred*1.1)
    with pytest.raises(ValueError, match='same baseline'):
        evaluate_stored_predictions(pd.concat([a,b]))


@pytest.mark.parametrize('factory', [make_objective_mse_cov, make_objective_mse_cov_surrogate])
def test_callback_does_not_cache_mutable_labels(factory):
    class Data:
        y = np.arange(1.,5.)
        def get_label(self): return self.y
        def get_weight(self): return None
    d = Data()
    p = np.ones(4)
    fun = factory(.7, 2.5)
    fun(p,d)
    d.y = d.y[::-1]
    np.testing.assert_allclose(fun(p,d)[0], factory(.7,2.5)(p,d)[0])


def test_zero_delta_and_nash_reason():
    table = path()
    table['delta_nl'] = 0.
    table.loc[table.rho == .4, 'delta_nl'] = .001
    s = select_path(table)
    assert s['zero_baseline_delta_nl'] and 'delta_nl' in s['binding']
    assert s['nash_details']['score'] <= 0
    table['vei'] = 0.
    assert 'baseline' in select_path(table)['nash_reason']


def test_nash_known_answer():
    result = select_path(path())
    assert result['nash'] == .3
    expected_losses = dict(prediction=.125, dispersion=0., regressivity=.7, nonlinear=0.)
    for key, expected in expected_losses.items():
        assert result['nash_details']['losses'][key] == pytest.approx(expected)
    assert result['nash_details']['score'] == pytest.approx(np.log(.875) + np.log(.3))


def test_final_metric_annotations():
    from soft_constrained_models.validation import annotate_final_metrics, selection_label, export_candidates

    table = pd.DataFrame({
        'objective': ['regression', 'mse_cov', 'mse_cov_surrogate', 'mse_cov',
                      'mse_cov', 'mse_cov_surrogate', 'affine', 'affine'],
        'rho': [0, 0, 0, .2, .5, .2, .3, .4],
        'b': [1, 1, 1, 1, 1, 1, 1.1, 1.2],
        'delta_nl': [np.nan, .1, .1, .11, .12, .09, .1, .2],
    })
    selections = {
        'mse_cov': {'constrained': .2, 'nash': .2},
        'mse_cov_surrogate': {'constrained': None, 'nash': .2},
        'affine': {'constrained': .3, 'nash': None},
    }
    result = annotate_final_metrics(table, selections)
    pd.testing.assert_frame_equal(result[table.columns], table)
    assert result.model_label.tolist() == [
        'Ordinary LightGBM', 'Shared custom baseline', 'Shared custom baseline',
        'Direct', 'Direct', 'Surrogate', 'Affine rescaling', 'Affine rescaling',
    ]
    assert [selection_label(row) for row in result.itertuples()] == [
        'Native baseline', 'Reference', 'Reference', 'Constrained + Nash',
        'Not selected', 'Nash', 'Constrained', 'Not selected',
    ]
    exported = export_candidates(result)
    assert exported.loc[6, 'affine_fraction'] == .3
    assert np.isnan(exported.loc[6, 'rho'])
    assert np.isnan(exported.loc[0, 'delta_nl'])
    assert not annotate_final_metrics(table, {}).selected_nash.any()
    assert not annotate_final_metrics(table, {}).selected_constrained.any()


def test_selection_reporting(capsys):
    from soft_constrained_models.validation import show_selections
    table = path().assign(objective='mse_cov')
    table['delta_nl'] = 0.
    table.loc[table.rho == .4, 'delta_nl'] = .001
    selections = {'mse_cov': select_path(table)}
    show_selections(table, selections)
    output = capsys.readouterr().out
    assert 'Baseline DeltaNL is zero' in output
    assert 'First cost violation after band entry' in output
    assert 'positive cost from zero baseline' in output
    assert 'CV |PRB| reduction' in output


def test_ccao_filters_nullable_flags():
    from examples.ccao import prepare_ccao
    data = pd.DataFrame(dict(meta_sale_price=[100]*4, meta_sale_date=['2020-01-01']*4,
        ind_pin_is_multicard=pd.array([False, True, pd.NA, False], dtype='boolean'),
        sv_is_outlier=pd.array([False, False, False, pd.NA], dtype='boolean')))
    assert prepare_ccao(data).index.tolist() == [0]
