import numpy as np
import pandas as pd
import pytest
from soft_constrained_models.model import train_lightgbm,predict_lightgbm,FittedModel


def test_fit_and_save(tmp_path):
    rng=np.random.default_rng(12); x=pd.DataFrame({'a':rng.normal(size=300),'b':pd.Categorical(np.tile(['a','b','c'],100))}); y=np.exp(12+x.a+rng.normal(size=len(x))*.3)
    params=dict(num_iterations=5,num_threads=2,seed=12,deterministic=True,force_col_wise=True)
    direct=train_lightgbm(x,y,objective='mse_cov',**params); surrogate=train_lightgbm(x,y,objective='mse_cov_surrogate',**params)
    np.testing.assert_array_equal(predict_lightgbm(direct,x),predict_lightgbm(surrogate,x))
    for objective in ('regression','mse_cov','mse_cov_surrogate','weighted_surrogate'):
        model=train_lightgbm(x,y,objective=objective,mse_cov_rho=0 if objective=='regression' else .4,**params)
        p=predict_lightgbm(model,x); assert np.all(np.isfinite(p)) and np.median(p)>1000
        np.testing.assert_allclose(np.exp(predict_lightgbm(model,x,log_scale=True)),p)
        model.save(tmp_path/'booster.txt'); np.testing.assert_array_equal(p,predict_lightgbm(FittedModel.load(tmp_path/'booster.txt'),x))
    with pytest.raises(ValueError): train_lightgbm(x,y,objective='mse_cov',log_sale_price=False,**params)
    with pytest.raises(ValueError): train_lightgbm(x,-y,**params)
    with pytest.raises(ValueError): train_lightgbm(x,y,weight=np.ones(len(y)),**params)
