"""Run from repository root: python examples/quick_start.py."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from soft_constrained_models.model import train_lightgbm,predict_lightgbm
from soft_constrained_models.validation import run_temporal_cv


def make_data(n=14000):
    rng=np.random.default_rng(2026); x=rng.normal(size=n); z=rng.normal(size=n)
    y=np.exp(12+.6*x+.3*z+.35*rng.normal(size=n))
    return pd.DataFrame(dict(sale_id=np.arange(n),sale_date=pd.date_range('2000-01-01',periods=n,freq='h'),sale_price=y,x=x,z=z))


if __name__=='__main__':
    d=make_data(); params=dict(num_iterations=25,num_leaves=15,learning_rate=.1,num_threads=2,deterministic=True,force_col_wise=True,seed=2026)
    result=run_temporal_cv(d,target='sale_price',date='sale_date',id_col='sale_id',predictors=['x','z'],rho_grid=[.1,.5,1,3],num_folds=3,params=params,affine=True)
    print('Synthetic demonstration only:')
    print(result['test_metrics'][['objective','rho','b','prb','rmse_log','delta_nl']].to_string(index=False))
    print('CV selections:',result['selections'])
    weighted=train_lightgbm(d[['x','z']],d.sale_price,objective='weighted_surrogate',mse_cov_rho=.5,**params)
    print('Native weighted prediction example:',predict_lightgbm(weighted,d[['x','z']].iloc[:3]))
