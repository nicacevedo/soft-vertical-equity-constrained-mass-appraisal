import numpy as np
import pandas as pd
from soft_constrained_models.selection import find_tolerance_band,select_constrained,select_nash
from soft_constrained_models.change_points import find_change_point_region
from soft_constrained_models.validation import chronological_split,temporal_folds,run_temporal_cv,evaluate_stored_predictions
from examples.quick_start import make_data


def path():
    base=dict(r_squared=.9,mae=100,mape=20,rmse_log=.3,cod=20,delta_nl=.1,median_ratio=.95,prd=1.1,prb=-.1,mki=.9,vei=-20,beta_log=-.15)
    rows=[]
    for rho,prb,mae in [(0,-.1,100),(.1,-.095,100),(.2,-.085,100),(.3,-.07,101),(.4,-.09,101),(.5,-.06,103),(.6,-.05,100)]:
        rows.append(dict(base,rho=rho,prb=prb,mae=mae,prd=1+abs(prb),mki=1-abs(prb),vei=prb*200))
    return pd.DataFrame(rows)


def test_band():
    p=path(); b=find_tolerance_band(p)
    assert b['points']==[.2,.3,.4] and b['binding']==['mae'] and b['first_failure']==.5
    assert select_constrained(p,b)==.3
    assert select_nash(p,b) in b['points']
    assert select_constrained(p,b,.8) is None
    assert not find_tolerance_band(p[p.rho<.5])['upper_established']
    p['prb']=0; assert find_tolerance_band(p)['points']==[]


def test_change_points_abstain():
    t=pd.concat([path().assign(fold=i,objective='mse_cov') for i in range(7)])
    assert find_change_point_region(t,'mse_cov')['region'] is None


def test_split_and_validation():
    d=make_data(14000); dev,test=chronological_split(d,'sale_date','sale_id')
    assert set(dev.sale_id).isdisjoint(test.sale_id)
    for train,valid in temporal_folds(dev,'sale_date',3):
        assert train.sale_date.max()<valid.sale_date.min()
    r=run_temporal_cv(d,target='sale_price',date='sale_date',id_col='sale_id',predictors=['x','z'],rho_grid=[.2],num_folds=2,params={'num_iterations':3,'num_threads':2},affine=False)
    m=evaluate_stored_predictions(r['cv_predictions'])
    a=r['cv_metrics'].sort_values(['objective','rho','fold']).delta_nl.to_numpy(); b=m.sort_values(['objective','rho','fold']).delta_nl.to_numpy()
    np.testing.assert_allclose(a,b)
    assert set(r['test_predictions'].sale_id).isdisjoint(r['cv_predictions'].sale_id)


def test_stable_change_point_region():
    # Synthetic path with a flat origin, improvement, then predictive harm.
    x=np.arange(30); rho=np.r_[0.,np.geomspace(.01,10,30)]
    equity=1-.025*np.maximum(x-6,0)
    harm=.006*np.maximum(x-18,0)
    table=pd.DataFrame(dict(rho=rho, prb=np.r_[-.1,-.1*equity],
        prd=np.r_[1.1,1+.1*equity],mki=np.r_[.9,1-.1*equity],
        vei=np.r_[-20,-20*equity],beta_log=np.r_[-.15,-.15*equity],
        r_squared=np.r_[.9,.9-harm],mae=np.r_[100,100+100*harm],
        mape=np.r_[20,20+20*harm],rmse_log=np.r_[.3,.3+harm],delta_nl=.1))
    folds=pd.concat([table.assign(objective='mse_cov',fold=i) for i in range(7)])
    result=find_change_point_region(folds,'mse_cov')
    assert result['region'] is not None and result['region'][0]<result['region'][1]
    flat=folds.copy()
    for c in ['prb','prd','mki','vei','beta_log','r_squared','mae','mape','rmse_log','delta_nl']:
        flat[c]=flat[c].iloc[0]
    assert find_change_point_region(flat,'mse_cov')['region'] is None
