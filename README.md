# Fair Property Tax: Reducing Regressivity in Machine-Learning Valuation

LightGBM objectives for vertical equity in mass appraisal, accompanying [Acevedo Villena, Lu, Wagner and Sparer (2026)](https://arxiv.org/abs/2611.27009).

- `mse_cov` (Direct): the covariance penalty implemented in CCAO's `lightsnip` package.
- `mse_cov_surrogate` (Surrogate): weighted squared error with the same penalty parameter, `mse_cov_rho`.

Surrogate assigns each training sale weight `1 + rho * (y - mean(y))^2`, where `y` is the natural log of sale price. Both objectives use the existing predictors and prediction workflow.

## CCAO and R

The new callback is [`make_objective_mse_cov_surrogate`](R/objectives.R) in `R/objectives.R`. See the [CCAO integration guide](docs/ccao_integration.md) for the exact changes to the training wrapper and configuration. The standalone R reference includes both objectives and requires LightGBM.

```sh
Rscript R/test_objectives.R
```

## Python quick start

From the repository root, using Python 3.11 or later:

```sh
python -m pip install -r requirements.txt
python examples/quick_start.py
```

The synthetic example compares penalties on chronological development folds and evaluates selected configurations on later sales. PRB measures price-related bias; log RMSE measures prediction error; DeltaNL estimates nonlinear residual structure beyond a straight-line relationship. An estimate of zero means the cross-fitted spline did not improve on the affine fit. The example illustrates the procedure, not an operational penalty recommendation.

For a custom-objective fit on dollar prices:

```python
from soft_constrained_models.model import train_lightgbm, predict_lightgbm

model = train_lightgbm(
    x, sale_price, objective="mse_cov_surrogate",
    mse_cov_rho=0.5, num_iterations=100, num_threads=4,
)
valuation = predict_lightgbm(model, new_data)
```

Use `mse_cov` for Direct or `regression` with zero penalty for native LightGBM. The penalty and tree count above are illustrative; reuse tuned model settings. The [methods note](docs/methods.md) explains the Python and R scaling conventions, penalty selection and optional weighted and affine alternatives.

## Evaluate on your own sales

Set the input path, unique sale ID, predictor list, model settings and penalty grid in [`params.yaml`](params.yaml).

```sh
python run_temporal_cv.py --config params.yaml
```

Use prepared CSV or Parquet data with positive sale prices and training-time predictors. The default uses strict calendar-date separation. Outputs include development paths, selection decisions, held-out metrics, ratio profiles, predictions and run metadata. See [methods](docs/methods.md) for the input and output conventions, and [reproduction](docs/reproduction.md) for the historical protocol. Keep the held-out sample independent of penalty selection.

## Historical implementation

CCAO's `mse_cov` was adapted from the historical `LGBCovPenalty` log-price residual (`diff`) formulation. The [original class, including the unlogged `div` mode](https://github.com/nicacevedo/soft-vertical-equity-constrained-mass-appraisal/blob/5089a2f4f10216fdaa877b5d3fedaea8ce664cb2/soft_constrained_models/boosting_models.py#L42), remains available at its original commit and on the [legacy branch](https://github.com/nicacevedo/soft-vertical-equity-constrained-mass-appraisal/tree/legacy). The current API is a new reference, not a drop-in replacement for historical Python imports.

## Verification and scope

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The reference provides functional training and validation tools. Numerical reproduction of the November paper and CCAO production validation remain separate milestones. The original research modules are available on the September submission tag; see [reproduction](docs/reproduction.md) for the remaining checks and licensing status. These objectives address sale-based vertical equity, rather than establishing statutory compliance or tax-burden equity directly.
