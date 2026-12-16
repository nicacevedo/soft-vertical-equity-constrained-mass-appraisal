# Adding Surrogate to lightsnip

The existing Direct objective is `mse_cov`, in [lightsnip/R/objectives.R](https://github.com/ccao-data/lightsnip/blob/master/R/objectives.R). Add `make_objective_mse_cov_surrogate(rho, y_mean)` from [our standalone R file](../R/objectives.R). It uses the same callback signature and scaling. The Direct implementation need not change.

The callback reads the fitting labels on the log scale, computes `w <- 1 + rho * (y_true - y_mean)^2`, and returns `grad = 2 * w * (preds - y_true)` and `hess = 2 * w`. Its Hessian is exact and observation-additive; it does not compute a global covariance. The caller must pass no additional case weights, finite log labels, and their fitting-sample mean. Use the current wrapper's target scale and initialization unchanged for this first integration.

## Proposed wiring

In [lightsnip/R/lightgbm.R](https://github.com/ccao-data/lightsnip/blob/master/R/lightgbm.R):

1. Before clearing `others$objective`, retain its value as the selected custom objective. Extend the current check for `mse_cov` to also accept `mse_cov_surrogate`. Keep extracting `mse_cov_rho` and removing it from `others` before forwarding parameters to LightGBM. Reject non-null additional `weight` for the custom objectives unless weighted formulations are explicitly implemented.
2. Reuse the existing fitting-row mean and factory dispatch after the `trn_index` split. Choose `make_objective_mse_cov` or `make_objective_mse_cov_surrogate` according to the retained identifier. Keep the existing `obj` callback and raw prediction handling. If exported, update the package namespace/documentation in the usual way.
3. Run the standalone test (`Rscript R/test_objectives.R`) and the package's existing regression tests. Check a native and custom zero-penalty fit, positive penalties, early-stopping splits and raw prediction/target handling. No claim of a tested R integration is made yet.

In [model-res-avm](https://github.com/ccao-data/model-res-avm), extend the objective/log-target validation in `R/setup.R`, document the option in `params.yaml`, and update the `lightsnip` dependency after the package change is merged. Check all objective-specific guards and metadata paths in the actual target commit.

```yaml
model:
  objective: mse_cov_surrogate
  log_sale_price: true
  parameter:
    mse_cov_rho: 1
```

This rho is illustrative, not recommended for deployment. Match the existing pipeline settings and select rho on development predictions. The native weighted option is also possible, but requires an audit of starting score and tree-level regularization before treating it as numerically equivalent.

## Scaling and cost

CCAO's current Direct uses baseline grad/hess `2*r` and `2`; the paper's Python implementation uses `r` and `1`. The supplied R functions preserve CCAO's convention, whereas Python uses Appendix D.2. Common positive scaling leaves the unregularized data-fit minimizer unchanged but may change fitted trees with fixed regularization. The paper also centers labels before custom training and restores the mean at inference; the R callback leaves initialization to `lightsnip`.

Surrogate adds only vector arithmetic to the existing custom callback. A native weighted fit can avoid the callback entirely. Neither version adds predictors or prediction-time requirements. Runtime and memory should be measured on the same dataset, parameters, threads and number of trees; the cost of additional validation fits is separate.

ΔNL, ratio plots, tolerance bands and selection run on stored development predictions; they do not belong in `lightsnip`. We can evaluate the new objective independently using the shared metrics and selection workflow. Use a commit-pinned link to the function once the reference branch is published.

## Reference configuration versus CCAO

The practical Python YAML is not a drop-in `model-res-avm` configuration. It uses `input.predictors` and `model.engine_params` for prepared-data comparisons; CCAO maintains its own `model.predictor.all` and engine settings. The standalone R callback does not require the Python configuration or diagnostics. The current integration is proposed, not a verified `lightsnip` pull request.
