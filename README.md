# Fair Property Tax: Reducing Regressivity in Machine-Learning Valuation

Practical reference code (not a numerical reproduction of the published tables) for the Direct and Surrogate covariance objectives in [Acevedo Villena, Lu, Wagner and Sparer (2026)](https://arxiv.org/abs/2611.27009). Both objectives modify squared log-price error; they do not change the predictors or require sale prices at prediction time. The Surrogate can also be implemented as weighted regression. An optional affine rescaling provides a no-refit comparator.

For log residuals `r = f - y` and centered fitting labels `c = y - mean(y)`, Direct adds `rho * mean(r*c)**2 / 2` to mean squared error. Surrogate minimizes `mean((1 + rho*c**2) * r**2)`. Its penalty upper-bounds squared covariance; the two objectives need not give the same model or monotone equity improvements.

## For CCAO and R users

Copy the relevant function from [`R/objectives.R`](R/objectives.R). The new objective is `make_objective_mse_cov_surrogate(rho, y_mean)`; its name, arguments and derivative scaling follow CCAO's `lightsnip` convention. See the [integration note](docs/ccao_integration.md) for the proposed dispatch changes. Only base R and LightGBM are required.

```sh
Rscript R/test_objectives.R
```

## Python quick start

From the repository root, using Python 3.11 or later:

```sh
python -m pip install -r requirements.txt
python examples/quick_start.py
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The example generates stylized log prices with predictor-dependent noise and compares both objectives over 14 positive penalties. It prints the complete development paths, selection decisions and held-out metrics for the selected candidates, followed by a separate illustration of linear and nonlinear residuals. A positive baseline ΔNL is possible without any penalty; a zero estimate means that the cross-fitted spline did not improve on an affine fit, not that nonlinear dependence has been ruled out. The example is a software demonstration, not evidence about assessment outcomes or a recommended penalty range. The held-out table labels the common custom baseline and identifies the rule(s) selecting each fitted configuration; abstentions are shown explicitly. The two methods use the same illustrative grid, but equal numeric penalties need not have equal strength.

### Use your existing model

The fixed weights are `1 + rho * (y - y.mean())**2`, where `y` contains the fitting rows' natural-log sale prices. For example:

```python
import numpy as np
import lightgbm as lgb
from soft_constrained_models.objectives import make_surrogate_weights

y = np.log(sale_price)  # positive verified dollar sale prices
weights = make_surrogate_weights(y, rho=0.5, y_mean=y.mean())
model = lgb.LGBMRegressor(objective="regression")
model.fit(x, y, sample_weight=weights)
valuation = np.exp(model.predict(new_data))
```

This implements the same Surrogate data-fit loss, not necessarily the same fitted boosting path as the paper. The penalty is illustrative. Reuse your tuned model settings.

For the two canonical custom objectives (Appendix D.2), the small wrapper takes dollar prices and handles log transformation, centering, and prediction restoration:

```python
from soft_constrained_models.model import train_lightgbm, predict_lightgbm

model = train_lightgbm(x, sale_price, objective="mse_cov_surrogate",
                       mse_cov_rho=0.5, num_iterations=100, num_threads=4)
valuation = predict_lightgbm(model, new_data)
```

Use `objective="mse_cov"` for Direct and `objective="regression"` with `mse_cov_rho=0` for native LightGBM. The Python callbacks in `objectives.py` use the low-level `lgb.train` convention `(preds, dtrain)` and paper scaling. The R callbacks instead match `lightsnip` scaling. Do not mix the two conventions in a fixed-hyperparameter comparison.

### Validate on your own sales

Set the data path, unique sale ID, explicit predictor and categorical-feature lists, model settings, and grid in [`params.yaml`](params.yaml). The CV runner compares both penalties and their shared zero-penalty baseline, over the configured penalty grid.

```sh
python run_temporal_cv.py --config params.yaml
```

The input must be a prepared CSV or Parquet with positive verified prices and dates; no large datasets are downloaded. All upstream features must be available at the relevant training cutoff. By default, training and validation cannot share a calendar date. The runner moves all boundary-day sales to validation. A thin CCAO adapter is in `examples/ccao.py`. Results are written to `output/`: predictions, fold metrics, CV summary, split counts and ID hashes, selections, normalized cost losses (above one violates a limit), held-out results, metadata, ratio-profile tables and plots. Final metric tables include `model_label`, `selected_constrained` and `selected_nash` (frozen development decisions). The default evaluates distinct selected configurations only. Set `selection.full_test_path: true` for the complete covariance path; affine remains selected-only. Both custom zero-penalty aliases are retained in full-path files but shown once in figures. The log-scale CV figures show the shared zero-penalty reference as a horizontal line and mark selected points. The [methods note](docs/methods.md) explains interpretation and data requirements. VEI uses halves for 20–50 sales, quartiles for 51–500 and deciles for 501 or more; fewer than 20 sales return an undefined estimate. The practical default uses R7 rank boundaries (IAAO 2026, Appendix E). This is a point estimate, not a compliance test.

To analyze existing predictions instead of refitting, provide a DataFrame to `evaluate_stored_predictions()` in `validation.py` with `sale_id`, `fold`, `objective`, `rho`, `y_true`, `y_pred`. Both price columns must be in dollars. Exported affine rows use `affine_fraction` instead of `rho` and can be read back by this evaluator. Each candidate needs the same sale rows as `mse_cov` at zero in that fold, and both custom origins must have identical predictions. For external data, use the same `vei_grouping` as the original run. Then call `summarize_cv()` and `select_path()` from `selection.py` separately for each method.

### Save a selected model

After development CV, choose a qualifying penalty from `selections.csv`. Refit on the eligible development data with the same predictors and parameters; do not use test results to choose the penalty. For the resulting `model` from `train_lightgbm()`:

```python
from soft_constrained_models.model import FittedModel

model.save("booster.txt")  # also writes booster.txt.json with the target offset
restored = FittedModel.load("booster.txt")
valuation = predict_lightgbm(restored, new_data)
```

Use named DataFrames with consistent categorical levels when predicting. NumPy arrays must retain their training column order.

## Scope and limitations

- The paper's tolerance bands and constrained/Nash rules use development CV only. A qualifying penalty is not guaranteed to generalize.
- ΔNL and ratio profiles are evaluation diagnostics, not new terms in either objective. A flatter slope alone does not establish equity.
- The descriptive change-point screen abstains until the original executed detector is recovered. It is not used by tolerance-band or Nash selection.
- `configs/paper.yaml` records the published grid and fold dates, but is deliberately disabled pending the original research artifacts. This is not a claim of numerical reproduction.
- These objectives address sale-based price patterns, not statutory compliance, unsold-property accuracy or tax burdens directly.

See [reproduction requirements](docs/reproduction.md) for outstanding scientific checks and licensing. Historical experimental code is preserved separately on the [legacy branch](https://github.com/nicacevedo/soft-vertical-equity-constrained-mass-appraisal/tree/legacy). License approval remains pending.
