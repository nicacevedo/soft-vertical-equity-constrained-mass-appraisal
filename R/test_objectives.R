source("R/objectives.R")
y <- log(c(100, 200, 300, 500, 900))
p <- y + c(.2, -.1, .05, -.2, .1)
rho <- .7
mu <- mean(y)
d <- lightgbm::lgb.Dataset(
    matrix(seq_along(y), ncol = 1),
    label = y,
    params = list(
      min_data_in_leaf = 1L,
      min_data_in_bin = 1L
    )
  )
lightgbm::lgb.Dataset.construct(d)
y <- lightgbm::get_field(d, "label")
mu <- mean(y)
for (method in c("direct", "surrogate")) {
  factory <- if (method == "direct") make_objective_mse_cov else make_objective_mse_cov_surrogate
  fun <- factory(rho, mu)
  loss <- function(p) {
    r <- p - y
    if (method == "direct") sum(r^2) + rho * length(y) / 2 * mean(r * (y - mu))^2
    else sum(make_surrogate_weights(y, rho, mu) * r^2)
  }
  ans <- fun(p, d)
  for (i in seq_along(p)) {
    step <- rep(0, length(p)); step[i] <- 1e-5
    stopifnot(abs((loss(p + step) - loss(p - step)) / 2e-5 - ans$grad[i]) < 1e-6)
    stopifnot(abs((fun(p + step, d)$grad[i] - fun(p - step, d)$grad[i]) / 2e-5 - ans$hess[i]) < 1e-6)
  }
  zero <- factory(0, mu)(p, d)
  stopifnot(isTRUE(all.equal(zero$grad, 2 * (p-y))), all(zero$hess == 2))
  set.seed(2026)
  x <- matrix(rnorm(200), ncol = 2); yt <- x[, 1] + rnorm(100) + 12
  dt <- lightgbm::lgb.Dataset(x, label = yt)
  fit <- lightgbm::lgb.train(params = list(verbosity = -1L, num_threads = 2L, min_data_in_leaf = 5L), data = dt, nrounds = 3L, obj = factory(rho, mean(yt)))
  pred <- predict(fit, x, type = "raw")
  stopifnot(
    length(pred) == nrow(x),
    all(is.finite(pred)),
    sd(pred) > 0
  )
}
cat("R objective checks passed\n")
