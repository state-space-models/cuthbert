r"""Implements statistical linear regression (SLR) linearization."""

from cuthbertlib.linearize.moments import MeanAndCholCovFunc
from cuthbertlib.quadrature import Quadrature, conditional_moments
from cuthbertlib.types import Array, ArrayLike


def linearize_slr(
    mean_and_chol_cov_function: MeanAndCholCovFunc,
    m: ArrayLike,
    chol_cov: ArrayLike,
    quadrature: Quadrature,
) -> tuple[Array, Array, Array]:
    r"""Uses SLR to linearize conditional mean and chol_cov functions.

    Takes a function `mean_and_chol_cov_function(x)` that returns the
    conditional mean and Cholesky factor of the covariance matrix of the distribution
    $p(y \mid x)$ for a given input `x`.

    Returns $(H, d, L)$ defining the statistical linear regression of the conditional
    distribution with respect to $x \sim N(m, P)$, where
    $P = \mathrm{chol\_cov} \, \mathrm{chol\_cov}^\top$, i.e.
    $p(y \mid x) \approx N(y \mid H x + d, L L^\top)$, with the expectations computed
    by the sigma points of `quadrature`.

    The linearization is computed in square root form (see
    `cuthbertlib.quadrature.conditional_moments`), so the conditional covariance
    returned by `mean_and_chol_cov_function` may be singular. In contrast,
    `chol_cov`, the Cholesky factor of the Gaussian that the function is linearized
    with respect to, must be invertible.

    Args:
        mean_and_chol_cov_function: A callable that returns the conditional mean and
            generalised Cholesky factor of the covariance matrix of the
            distribution for a given input.
        m: Mean of the Gaussian to linearize with respect to.
        chol_cov: Generalised Cholesky factor of the covariance of the Gaussian to
            linearize with respect to.
        quadrature: The quadrature rule to use for the linearization, e.g.
            `cuthbertlib.quadrature.cubature.weights(dim_x)`.

    Returns:
        Linearized matrix, shift, and Cholesky factor of the linearized covariance
            matrix.

    References:
        - Simo Särkkä and Lennart Svensson (2023). *Bayesian Filtering and
            Smoothing*, 2nd edition, Cambridge University Press. Section 9.5.
    """

    def mean_fn(x: ArrayLike) -> Array:
        return mean_and_chol_cov_function(x)[0]

    def chol_cov_fn(x: ArrayLike) -> Array:
        return mean_and_chol_cov_function(x)[1]

    return conditional_moments(
        mean_fn, chol_cov_fn, m, chol_cov, quadrature, mode="sqrt"
    )
