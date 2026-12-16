# CCAO integration: `mse_cov_surrogate`

Add Surrogate alongside the existing `mse_cov` objective in `lightsnip`. Both use `mse_cov_rho` and natural-log sale prices. The paper centers training labels before boosting; CCAO's current wrapper uses uncentered log prices. Preserve CCAO's initialization for this integration.

## Objective

For training labels `y`, predictions `f`, residuals `r = f - y`, and centered labels `c = y - mean(y)`, let `C = mean(r * c)` and `n = length(y)`.

| Objective | Sum-scale loss corresponding to the R callback |
|---|---|
| `mse_cov` | `sum(r^2) + rho * n * C^2 / 2` |
| `mse_cov_surrogate` | `sum((1 + rho * c^2) * r^2)` |

Dividing by `n` gives the paper's mean-scale losses. The Python reference uses half the R gradient and Hessian; fixed regularization can make the boosting paths differ.

The standalone implementation is in [R/objectives.R](../R/objectives.R). The upstream factory should follow existing roxygen and error-handling conventions. Its computational core is:

```r
function(preds, dtrain) {
  y_true <- lightgbm::get_field(dtrain, "label")
  r <- as.numeric(preds) - y_true
  w <- 1 + rho * (y_true - y_mean)^2
  list(grad = 2 * w * r, hess = 2 * w)
}
```

`rho` is finite and nonnegative; `y_mean` is the finite mean of the actual training labels. The Hessian is exact and diagonal.

## Wire into `lightsnip`

In `R/objectives.R`, add the factory `make_objective_mse_cov_surrogate(rho, y_mean)`. In `train_lightgbm()` (`R/lightgbm.R`), extend the existing custom-objective branch to recognize both names. Preserve the requested name before clearing `others$objective` and `others$num_class`. Extract `mse_cov_rho` as before. Reject additional case weights for the new Surrogate objective; leave Direct unchanged.

In the existing objective-handling block, retain the requested name and use it to choose the factory:

```r
custom_name <- others$objective
# Within the existing custom branch, before clearing others$objective:
if (identical(custom_name, "mse_cov_surrogate") && !is.null(weight)) {
  rlang::abort("`mse_cov_surrogate` does not support additional case weights.")
}
```

After the existing early-stopping split, replace the Direct-only factory call with:

```r
factory <- if (identical(custom_name, "mse_cov")) {
  make_objective_mse_cov
} else {
  make_objective_mse_cov_surrogate
}
custom_objective <- factory(rho = mse_cov_rho_val, y_mean = mean(y[trn_index]))
```

Keep the existing `obj` wiring and raw-prediction handling. Test derivatives, zero-penalty agreement with Direct, invalid inputs and a parsnip fit/predict with early stopping. Regenerate package documentation with roxygen2.

## Wire into `model-res-avm`

Extend the log-price guard in `R/setup.R` to both objectives. Document the new objective and shared parameter in `params.yaml` and correct the Direct loss comment in the training script. Keep the default configuration unchanged. Pin `renv.lock` to the approved `lightsnip` commit after integration.

Example configuration (illustrative penalty):

```yaml
model:
  objective: mse_cov_surrogate
  log_sale_price: true
  parameter:
    mse_cov_rho: 1
```

These are CCAO configuration fields, not the reference Python YAML schema.

## Evaluation

Compare against ordinary LightGBM, the shared custom zero-penalty baseline and existing Direct, using the same training and evaluation data, model settings and thread count. Choose penalties on development data. Compare prediction, PRB, PRD, MKI, COD, ratio level and ratio profiles at comparable equity improvement or cost limits. DeltaNL and selection tools belong in evaluation, not in the callback.

Surrogate needs only vector arithmetic, with no global covariance reduction or extra prediction features. Measure total training time and peak memory in CCAO's pipeline. Native weighted regression is a separate research alternative because initialization and regularization can differ.

The standalone R callback has passed reference tests. Integration through the upstream package and operational evaluation remain to be verified.
