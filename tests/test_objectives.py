import numpy as np
import pytest
from soft_constrained_models.objectives import make_objective_mse_cov,make_objective_mse_cov_surrogate,make_surrogate_weights


class Data:
    def __init__(self,y,weight=None): self.y=np.asarray(y); self.weight=weight
    def get_label(self): return self.y
    def get_weight(self): return self.weight


@pytest.mark.parametrize('factory,method',[(make_objective_mse_cov,'direct'),(make_objective_mse_cov_surrogate,'surrogate')])
def test_derivatives(factory,method):
    y=np.array([1.,2,4,7]); p=y+np.array([.2,-.3,.4,-.1]); c=y-y.mean(); n=len(y); rho=.7
    d=Data(y); objective=factory(rho,y.mean()); g,h=objective(p,d)
    def loss(pred):
        e=pred-y
        return .5*np.sum(e**2)+(.25*rho*n*np.mean(e*c)**2 if method=='direct' else .5*rho*np.sum((e*c)**2))
    for i in range(n):
        step=np.eye(n)[i]*1e-5
        assert g[i]==pytest.approx((loss(p+step)-loss(p-step))/2e-5,abs=1e-9)
        assert h[i]==pytest.approx((objective(p+step,d)[0][i]-objective(p-step,d)[0][i])/2e-5,abs=1e-9)
    np.testing.assert_array_equal(objective(y,d)[0],np.zeros(n))
    g0,h0=factory(0,y.mean())(p,d); np.testing.assert_array_equal(g0,p-y); np.testing.assert_array_equal(h0,np.ones(n))
    assert np.mean((p-y)*c)**2 <= np.mean(((p-y)*c)**2)
    with pytest.raises(ValueError): factory(-1,y.mean())
    with pytest.raises(ValueError): factory(rho,y.mean())(p,Data(y,np.ones(n)))
    # Dataset-scoped cache must not retain previous labels.
    np.testing.assert_allclose(objective(p,Data(y+1))[0],factory(rho,y.mean())(p,Data(y+1))[0])


def test_weights():
    np.testing.assert_array_equal(make_surrogate_weights(np.ones(3),5,1),np.ones(3))
    with pytest.raises(ValueError): make_surrogate_weights([np.nan],1,0)
