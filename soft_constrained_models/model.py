"""Fit on dollar prices; predict on dollar prices unless log_scale is requested."""
from dataclasses import dataclass
from pathlib import Path
import json
import lightgbm as lgb
import numpy as np
from .objectives import make_objective_mse_cov, make_objective_mse_cov_surrogate, make_surrogate_weights


@dataclass
class FittedModel:
    booster: lgb.Booster
    objective: str
    mse_cov_rho: float
    log_sale_price: bool
    y_mean: float
    offset: float

    def save(self, path):
        path = Path(path)
        self.booster.save_model(str(path))
        metadata = vars(self).copy()
        del metadata['booster']
        Path(str(path) + '.json').write_text(json.dumps(metadata, indent=2))

    @classmethod
    def load(cls, path):
        metadata = json.loads(Path(str(path) + '.json').read_text())
        return cls(lgb.Booster(model_file=str(path)), **metadata)


def train_lightgbm(x, y, objective='regression', mse_cov_rho=0.0,
                   log_sale_price=True, num_iterations=100,
                   categorical_feature='auto', **params):
    """Canonical fixed-iteration fit. y is always in dollars."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(x) != len(y) or not len(y) or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Expected aligned, positive finite dollar prices')
    rho = float(mse_cov_rho)
    if not np.isfinite(rho) or rho < 0:
        raise ValueError('Invalid mse_cov_rho')
    if objective not in ('regression', 'mse_cov', 'mse_cov_surrogate', 'weighted_surrogate'):
        raise ValueError('Unknown objective')
    if objective != 'regression' and not log_sale_price:
        raise ValueError('Covariance methods require log_sale_price=true')
    if objective == 'regression' and rho != 0:
        raise ValueError('Native regression does not use mse_cov_rho')
    if int(num_iterations) != num_iterations or num_iterations <= 0:
        raise ValueError('num_iterations must be a positive integer')
    params.setdefault('num_threads', 1)
    forbidden = {'weight', 'sample_weight', 'early_stopping_round', 'early_stopping_rounds', 'early_stop', 'num_boost_round', 'n_estimators', 'num_iteration', 'num_trees', 'num_round', 'num_rounds'}
    if forbidden.intersection(params):
        raise ValueError('Use fixed num_iterations; additional weights and early stopping are unsupported')
    y_log = np.log(y) if log_sale_price else y
    y_mean = float(y_log.mean())
    offset = 0.0
    weights = None
    obj = 'regression'
    if objective in ('mse_cov', 'mse_cov_surrogate'):
        offset = y_mean
        y_log = y_log - offset
        factory = make_objective_mse_cov if objective == 'mse_cov' else make_objective_mse_cov_surrogate
        # Dataset labels are stored in single precision by LightGBM.
        obj = factory(rho, float(y_log.astype(np.float32).astype(float).mean()))
    elif objective == 'weighted_surrogate':
        weights = make_surrogate_weights(y_log, rho, y_mean)
    dtrain = lgb.Dataset(x, label=y_log, weight=weights, categorical_feature=categorical_feature)
    booster = lgb.train({'verbosity': -1, **params, 'objective': obj}, dtrain, num_boost_round=int(num_iterations))
    return FittedModel(booster, objective, rho, log_sale_price, y_mean, offset)


def predict_lightgbm(model, new_data, *, log_scale=False):
    pred = model.booster.predict(new_data, validate_features=True) + model.offset
    if model.log_sale_price:
        return pred if log_scale else np.exp(pred)
    if log_scale:
        if (pred <= 0).any():
            raise ValueError('Nonpositive dollar predictions cannot be logged')
        return np.log(pred)
    return pred
