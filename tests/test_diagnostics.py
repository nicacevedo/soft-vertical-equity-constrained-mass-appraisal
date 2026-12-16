import numpy as np
import pandas as pd
import pytest
from soft_constrained_models.diagnostics import DeltaNL,compute_ratio_profile,compute_trough_depth
from soft_constrained_models.posthoc import affine_rescale,calibrate_affine_scale


def test_delta():
    z=np.linspace(-2,2,1000); p=np.exp(12+z); delta=DeltaNL(p)
    assert delta(p*np.exp(.1*z))==pytest.approx(0,abs=1e-8)
    assert delta(p*np.exp(.1*z**2))>.95
    assert np.isnan(delta(p))
    assert delta(p*np.exp(.1*z**2))==DeltaNL(p)(p*np.exp(.1*z**2))


def test_profile_and_affine():
    p=np.arange(1.,101); table=compute_ratio_profile(p,p,10)
    assert len(table)==10 and table.n.sum()==100
    assert compute_trough_depth(pd.DataFrame({'median_ratio':[1,.8,1.1]}))==pytest.approx(.2)
    np.testing.assert_array_equal(affine_rescale(p,20,1),p)
    assert calibrate_affine_scale([-.2,-.2])==pytest.approx(1.25)


def test_hash_folds_and_order():
    import hashlib
    from soft_constrained_models.diagnostics import identifier_fold_assignment
    ids = np.array([f'sale-{i}' for i in range(1000)])
    expected = [int(hashlib.sha256(f'paper_v6_delta_nl_v1|{i}'.encode()).hexdigest()[:16], 16) % 5 for i in ids]
    np.testing.assert_array_equal(identifier_fold_assignment(ids), expected)
    p = np.exp(np.linspace(10, 14, len(ids)))
    v = p * np.exp(.1 * (np.log(p)-12)**2)
    order = np.random.default_rng(12).permutation(len(ids))
    assert DeltaNL(p, ids)(v) == pytest.approx(DeltaNL(p[order], ids[order])(v[order]), abs=1e-12)
    np.testing.assert_array_equal(identifier_fold_assignment([ids[0], ids[1], ids[0]])[[0,2]], [expected[0]]*2)


def test_bootstrap_preserves_source_ids(monkeypatch):
    import soft_constrained_models.validation as validation
    original = validation.evaluate_stored_predictions
    observed = []
    def inspect(predictions, **kwargs):
        assert predictions.diagnostic_id.nunique() < predictions.sale_id.nunique()
        assert predictions.groupby('sale_id').diagnostic_id.nunique().eq(1).all()
        observed.append(True)
        return original(predictions, **kwargs)
    monkeypatch.setattr(validation, 'evaluate_stored_predictions', inspect)
    rng = np.random.default_rng(1)
    p = np.exp(rng.normal(12, .6, 120))
    data = pd.DataFrame(dict(sale_id=np.arange(120), fold=1, objective='mse_cov', rho=0., y_true=p, y_pred=p*np.exp(rng.normal(0,.2,120))))
    validation.paired_sale_bootstrap(data, replicates=1)
    assert observed == [True]


def test_identifier_estimator_against_direct_regressions():
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import SplineTransformer
    from soft_constrained_models.diagnostics import identifier_fold_assignment
    rng = np.random.default_rng(51)
    p = np.exp(rng.normal(12, .6, 500))
    v = p * np.exp(.1 * (np.log(p)-12)**2 + rng.normal(0,.03,len(p)))
    ids = np.array([f"row-{i:04d}" for i in range(len(p))])
    folds = identifier_fold_assignment(ids)
    y = np.log(p)
    z = ((y-y.mean())/y.std()).reshape(-1,1)
    e = np.log(v)-y
    a, b = np.empty_like(e), np.empty_like(e)
    for k in range(5):
        train = folds != k
        test = ~train
        a[test] = LinearRegression(fit_intercept=True).fit(z[train], e[train]).predict(z[test])
        spline = SplineTransformer(n_knots=8, degree=3, knots='quantile', include_bias=False)
        basis = spline.fit_transform(z[train])
        b[test] = LinearRegression(fit_intercept=True).fit(basis, e[train]).predict(spline.transform(z[test]))
    expected = max(0., (np.mean((e-a)**2)-np.mean((e-b)**2))/e.var())
    assert DeltaNL(p, ids)(v) == pytest.approx(expected, abs=1e-12)
