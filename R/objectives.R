# Standalone lightsnip-compatible callbacks. Log-price labels only.
# Scaling: twice the canonical Python derivatives (paper Appendix D.2).
# No extra case weights. Compute y_mean on the actual fitting rows.

make_objective_mse_cov <- function(rho, y_mean) {
  stopifnot(length(rho) == 1L, is.finite(rho), rho >= 0,
            length(y_mean) == 1L, is.finite(y_mean))
  function(preds, dtrain) {
    y_true <- lightgbm::get_field(dtrain, "label")
    y_centered <- y_true - y_mean
    r <- as.numeric(preds) - y_true
    cov_val <- mean(r * y_centered)
    list(grad = 2 * r + rho * cov_val * y_centered,
         hess = 2 + rho * y_centered^2 / length(y_true))
  }
}

make_objective_mse_cov_surrogate <- function(rho, y_mean) {
  stopifnot(length(rho) == 1L, is.finite(rho), rho >= 0,
            length(y_mean) == 1L, is.finite(y_mean))
  function(preds, dtrain) {
    y_true <- lightgbm::get_field(dtrain, "label")
    r <- as.numeric(preds) - y_true
    w <- 1 + rho * (y_true - y_mean)^2
    list(grad = 2 * w * r, hess = 2 * w)
  }
}

make_surrogate_weights <- function(y, rho, y_mean = mean(y)) {
  stopifnot(length(y) > 0L, all(is.finite(y)), length(rho) == 1L,
            is.finite(rho), rho >= 0, length(y_mean) == 1L, is.finite(y_mean))
  1 + rho * (y - y_mean)^2
}
