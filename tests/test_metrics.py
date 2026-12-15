import numpy as np
import pytest
from soft_constrained_models.metrics import evaluate_predictions


def test_perfect_predictions():
    y=np.arange(1.,1001); m=evaluate_predictions(y,y)
    for key in ['mae','mape','rmse_log','cod','prb','vei','beta_log','cov']: assert m[key]==pytest.approx(0)
    for key in ['r_squared','median_ratio','mean_ratio','weighted_mean_ratio','prd','mki']: assert m[key]==pytest.approx(1)


def test_ratio_units_and_proxy():
    p=np.array([100.,200.,300.]); v=np.array([150.,200.,225.]); r=v/p; m=evaluate_predictions(p,v)
    assert m['median_ratio']==1
    assert m['mae']==pytest.approx(125/3)
    assert m['mape']==pytest.approx(25)
    assert m['cod']==pytest.approx(25)
    proxy=.5*(p+v); assert m['prb']==pytest.approx(np.polyfit(np.log2(proxy/np.median(proxy)),r-1,1)[0])
    assert np.isnan(m['vei'])
    with pytest.raises(ValueError): evaluate_predictions(p,-v)


def test_mki_ties():
    p=np.array([1.,1.,3.,5.]); v=np.array([1.,3.,2.,4.]); idx=[1,0,2,3]; q=(np.arange(4)+.5)/4
    expected=(2*np.dot(v[idx],q)/v.sum()-1)/(2*np.dot(p[idx],q)/p.sum()-1)
    assert evaluate_predictions(p,v)['mki']==pytest.approx(expected)
