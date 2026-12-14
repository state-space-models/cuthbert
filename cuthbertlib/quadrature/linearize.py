"""Implements quadrature-based linearization of conditional moments and functional."""

from typing import Callable

import jax.numpy as jnp
from jax import vmap
from jax.scipy.linalg import cho_solve

from cuthbertlib.linalg import tria
from cuthbertlib.quadrature.common import Quadrature, SigmaPoints
from cuthbertlib.types import Array, ArrayLike, MeanAndCholCovFunc

__all__ = ["conditional_moments", "functional"]


def conditional_moments(
    mean_and_chol_cov_fn: MeanAndCholCovFunc,
    m: ArrayLike,
    chol_cov: ArrayLike,
    quadrature: Quadrature,
) -> tuple[Array, Array, Array]:
    r"""Linearizes the conditional mean and covariance of a Gaussian distribution.

    For $X \sim N(m, P)$ with $P = \mathrm{chol\_cov} \, \mathrm{chol\_cov}^\top$ and
    a conditional distribution of $Y$ given $X = x$ with mean $\mu(x)$ and covariance
    $\Sigma(x) = C(x) C(x)^\top$, computes the statistical linear regression
    $Y \approx A X + b + \epsilon$ with $\epsilon \sim N(0, L L^\top)$, using the
    sigma points of `quadrature`.

    The covariance is computed in square-root form throughout, so $C(x)$ may be
    singular. `chol_cov` must be invertible.

    Args:
        mean_and_chol_cov_fn: A callable that returns the conditional mean
            $\mathbb{E}[Y \mid x]$ and a generalised Cholesky factor of the
            conditional covariance $\mathbb{C}[Y \mid x]$ for a given input `x`.
        m: The mean of the Gaussian distribution.
        chol_cov: A generalised Cholesky factor of the covariance of the Gaussian
            distribution.
        quadrature: The quadrature object with the weights and sigma-points.

    Returns:
        A, b, L: The linearized model parameters, where $L$ is a lower-triangular
            square-root (generalised Cholesky) factor.
    """
    chol = tria(jnp.asarray(chol_cov))
    x_pts: SigmaPoints = quadrature.get_sigma_points(m, chol)

    mean_pts, chol_pts = vmap(mean_and_chol_cov_fn)(x_pts.points)
    f_pts = SigmaPoints(mean_pts, x_pts.wm, x_pts.wc)
    Psi_x = x_pts.covariance(f_pts)

    A = cho_solve((chol, True), Psi_x).T
    b = f_pts.mean - A @ m

    # Factor the regression residuals directly to avoid covariance downdates,
    # which can lose small noise variances or fail for singular residuals.
    residuals = f_pts.points - f_pts.mean - (x_pts.points - m) @ A.T
    weighted_residuals = jnp.sqrt(x_pts.wc[:, None]) * residuals

    temp = jnp.sqrt(x_pts.wc[:, None, None]) * chol_pts
    # Lay the per-point factors side by side: (n_pts, d, k) -> (d, n_pts * k).
    temp = jnp.transpose(temp, [1, 0, 2]).reshape(temp.shape[1], -1)
    chol_Q = tria(jnp.concatenate([weighted_residuals.T, temp], axis=1))
    return A, b, chol_Q


def functional(
    fn: Callable[[ArrayLike], Array],
    chol_S: ArrayLike,
    m: ArrayLike,
    chol_cov: ArrayLike,
    quadrature: Quadrature,
) -> tuple[Array, Array, Array]:
    r"""Linearizes a nonlinear function of a Gaussian distribution.

    For a given Gaussian distribution $p(x) = N(x \mid m, P)$,
    and $Y = f(X) + \epsilon$, where $\epsilon$ is a zero-mean Gaussian noise
    with covariance $S = \mathrm{chol\_S} \, \mathrm{chol\_S}^\top$, this function
    computes an approximation $Y = A X + b + \epsilon$ using the sigma points of
    `quadrature`.

    Args:
        fn: The function $f$ in $Y = f(X) + N(0, S)$.
        chol_S: A generalised Cholesky factor of the noise covariance $S$.
        m: The mean of the Gaussian distribution.
        chol_cov: A generalised Cholesky factor of the covariance of the Gaussian
            distribution.
        quadrature: The quadrature object with the weights and sigma-points.

    Returns:
        A, b, L: The linearized model parameters, where $L$ is a lower-triangular
            square-root (generalised Cholesky) factor.

    Notes:
        This method only supports additive noise. For non-additive noise, use
        `conditional_moments` or the Taylor linearization method.
    """
    chol_S = jnp.asarray(chol_S)

    def mean_and_chol_cov_fn(x: ArrayLike) -> tuple[Array, Array]:
        return fn(x), chol_S

    return conditional_moments(mean_and_chol_cov_fn, m, chol_cov, quadrature)
