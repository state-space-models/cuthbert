r"""Implements statistical linear regression (SLR) linearization using quadrature."""

from typing import cast, overload

from cuthbertlib.linearize.moments import MeanAndCholCovFunc, MeanAndCholCovFuncAux
from cuthbertlib.quadrature import Quadrature, conditional_moments
from cuthbertlib.types import Array, ArrayLike, ArrayTree


@overload
def linearize_quadrature(
    mean_and_chol_cov_function: MeanAndCholCovFunc,
    m: ArrayLike,
    chol_cov: ArrayLike,
    quadrature: Quadrature,
    has_aux: bool = False,
) -> tuple[Array, Array, Array]: ...
@overload
def linearize_quadrature(
    mean_and_chol_cov_function: MeanAndCholCovFuncAux,
    m: ArrayLike,
    chol_cov: ArrayLike,
    quadrature: Quadrature,
    has_aux: bool = True,
) -> tuple[Array, Array, Array, ArrayTree]: ...


def linearize_quadrature(
    mean_and_chol_cov_function: MeanAndCholCovFunc | MeanAndCholCovFuncAux,
    m: ArrayLike,
    chol_cov: ArrayLike,
    quadrature: Quadrature,
    has_aux: bool = False,
) -> tuple[Array, Array, Array] | tuple[Array, Array, Array, ArrayTree]:
    r"""Uses SLR and quadrature to linearize conditional mean and chol_cov functions.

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

    `mean_and_chol_cov_function` has the following signature with `has_aux` = False:
    ```
    m, chol = mean_and_chol_cov_function(x)
    ```
    or with `has_aux` = True:
    ```
    m, chol, aux = mean_and_chol_cov_function(x)
    ```
    The auxiliary value is not used in the linearization. The returned `aux` is
    the one from evaluating `mean_and_chol_cov_function` at the mean `m`.

    Args:
        mean_and_chol_cov_function: A callable that returns the conditional mean and
            generalised Cholesky factor of the covariance matrix of the
            distribution for a given input.
        m: Mean of the Gaussian to linearize with respect to.
        chol_cov: Generalised Cholesky factor of the covariance of the Gaussian to
            linearize with respect to.
        quadrature: The quadrature rule to use for the linearization, e.g.
            `cuthbertlib.quadrature.cubature.weights(dim_x)`.
        has_aux: Whether `mean_and_chol_cov_function` returns an auxiliary value.

    Returns:
        Linearized matrix, shift, and Cholesky factor of the linearized covariance
            matrix. The auxiliary value evaluated at `m` is also returned if
            `has_aux` is `True`.

    References:
        - Simo Särkkä and Lennart Svensson (2023). *Bayesian Filtering and
            Smoothing*, 2nd edition, Cambridge University Press. Section 9.5.
    """

    def mean_fn(x: ArrayLike) -> Array:
        return mean_and_chol_cov_function(x)[0]

    def chol_cov_fn(x: ArrayLike) -> Array:
        return mean_and_chol_cov_function(x)[1]

    H, d, L = conditional_moments(
        mean_fn, chol_cov_fn, m, chol_cov, quadrature, mode="sqrt"
    )
    if has_aux:
        mean_and_chol_cov_function = cast(
            MeanAndCholCovFuncAux, mean_and_chol_cov_function
        )
        aux = mean_and_chol_cov_function(m)[2]
        return H, d, L, aux
    return H, d, L
