# Gaussian Filters and Smoothers

- [Exact Kalman](kalman.md) - exact inference in linear Gaussian state-space models.
- [Moments](moments.md) - approximate Gaussian inference in state-space models, with
specified conditional mean and (Cholesky) covariance functions.
- [SLR](slr.md) - approximate Gaussian inference in state-space models, with
specified conditional mean and (Cholesky) covariance functions linearized by
statistical linear regression with sigma points (cubature or Gauss-Hermite Kalman
filters and smoothers). Unscented rules are not yet supported.
- [Taylor](taylor.md) - approximate Gaussian inference via linearization of log
densities.

Note that the moments and Taylor methods can be considered variants of the extended
Kalman filter.

The core atomic functions can be found in [`cuthbertlib.kalman`](../../api_cuthbertlib/kalman.md).

## Gaussian Filters and Smoothers in `cuthbert`

--8<-- "cuthbert/gaussian/README.md:gaussian_filters_and_smoothers"
