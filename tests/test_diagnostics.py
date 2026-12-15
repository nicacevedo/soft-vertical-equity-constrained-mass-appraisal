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
