r"""Implements quadrature-based (statistical) linearization."""

from cuthbertlib.linearize.moments import MeanAndCholCovFunc
from cuthbertlib.quadrature import Quadrature, conditional_moments
from cuthbertlib.types import Array, ArrayLike


def linearize_quadrature(
    mean_and_chol_cov_function: MeanAndCholCovFunc,
    m: ArrayLike,
    chol_cov: ArrayLike,
    quadrature: Quadrature,
) -> tuple[Array, Array, Array]:
    r"""Statistically linearizes conditional mean and chol_cov functions.

    Takes a function `mean_and_chol_cov_function(x)` that returns the
    conditional mean and Cholesky factor of the covariance matrix of the distribution
    $p(y \mid x)$ for a given input `x`.

    Returns $(H, d, L)$ defining the statistical linear regression of the conditional
    distribution with respect to $x \sim N(m, \mathrm{chol\_cov} \,
    \mathrm{chol\_cov}^\top)$, i.e. $p(y \mid x) \approx N(y \mid H x + d, L L^\top)$,
    with the expectations computed by the sigma points of `quadrature`.

    Unlike `linearize_moments`, which uses the Jacobian of the mean at a single
    point, this is the best linear-Gaussian approximation in expectation over the
    Gaussian on $x$, and is exact for linear-Gaussian conditionals.

    The linearization is computed in square root form (see
    `cuthbertlib.quadrature.conditional_moments`), so the conditional covariance
    $\mathrm{chol\_cov}(x) \, \mathrm{chol\_cov}(x)^\top$ may be singular. The
    Cholesky factor of the Gaussian on $x$ must be invertible.

    Args:
        mean_and_chol_cov_function: A callable that returns the conditional mean and
            (generalised) Cholesky factor of the covariance matrix of the
            distribution for a given input.
        m: Mean of the Gaussian to linearize with respect to.
        chol_cov: (Generalised) Cholesky factor of the covariance of the Gaussian to
            linearize with respect to.
        quadrature: Quadrature rule for the dimension of $x$, e.g.
            `cuthbertlib.quadrature.cubature.weights(dim_x)`.

    Returns:
        Linearized matrix, shift, and Cholesky factor of the linearized covariance
            matrix.
    """

    def mean_fn(x: ArrayLike) -> Array:
        return mean_and_chol_cov_function(x)[0]

    def chol_cov_fn(x: ArrayLike) -> Array:
        return mean_and_chol_cov_function(x)[1]

    return conditional_moments(
        mean_fn, chol_cov_fn, m, chol_cov, quadrature, mode="sqrt"
    )
