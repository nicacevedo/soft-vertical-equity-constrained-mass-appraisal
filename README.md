# Fair Property Tax: Reducing Regressivity in Machine-Learning Valuation

Reference code for the Direct and Surrogate covariance objectives in [Acevedo Villena, Lu, Wagner and Sparer (2026)](https://arxiv.org/abs/2611.27009). Both objectives modify squared log-price error; they do not change the predictors or require sale prices at prediction time. The Surrogate can also be implemented as weighted regression. An optional affine rescaling provides a no-refit comparator.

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

The example generates its own data. It is a software demonstration, not evidence about assessment outcomes.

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

Set the data path, unique sale ID, explicit predictor and categorical-feature lists, model settings, and grid in [`params.yaml`](params.yaml). The CV runner compares both penalties and their shared zero-penalty baseline, irrespective of the illustrative single-fit objective/rho fields.

```sh
python run_temporal_cv.py --config params.yaml
```

The input must be a prepared CSV or parquet with positive verified prices and dates; no large datasets are downloaded. A thin CCAO adapter is in `examples/ccao.py`. Results are written to `output/`: predictions, fold metrics, CV summary, selections, held-out results, metadata and plots. The [methods note](docs/methods.md) explains interpretation and data requirements. Use larger validation blocks if VEI is undefined (this reference implements the paper's large-sample decile version only).

To analyze existing predictions instead of refitting, provide a DataFrame to `evaluate_stored_predictions()` in `validation.py` with `sale_id`, `fold`, `objective`, `rho`, `y_true`, `y_pred`. Both price columns must be in dollars. Each candidate needs the same sale rows as `mse_cov` at zero in that fold. Then call `summarize_cv()` and `select_path()` from `selection.py` separately for each method.

## Scope and limitations

- The paper's tolerance bands and constrained/Nash rules use development CV only. A qualifying penalty is not guaranteed to generalize.
- ΔNL and ratio profiles are evaluation diagnostics, not new terms in either objective. A flatter slope alone does not establish equity.
- The optional change-point screen follows the published structure but uses explicitly documented raw-path conventions pending comparison with the original executed scripts.
- `configs/paper.yaml` records the published grid and fold dates, but is deliberately disabled until the original data, split IDs and full tuned settings are verified. This is not a claim of numerical reproduction.
- These objectives address sale-based price patterns, not statutory compliance, unsold-property accuracy or tax burdens directly.

See [refactor status](docs/refactor_status.md) for verification and outstanding items. The earlier experimental implementation should be retained in the `legacy` branch before merging this replacement tree. License approval remains pending.
