"""Implements cubature quadrature."""

from typing import NamedTuple

import jax.numpy as jnp

from cuthbertlib.quadrature.common import SigmaPoints
from cuthbertlib.types import Array, ArrayLike

__all__ = ["weights", "CubatureQuadrature"]


class CubatureQuadrature(NamedTuple):
    """Cubature quadrature.

    Attributes:
        wm: The mean weights.
        wc: The covariance weights.
        xi: The unit sigma points, for a standard normal distribution. They are
            shifted and scaled by the mean and Cholesky factor in `get_sigma_points`.
    """

    wm: Array
    wc: Array
    xi: Array

    def get_sigma_points(self, m: ArrayLike, chol: ArrayLike) -> SigmaPoints:
        """Get the sigma points.

        Args:
            m: The mean.
            chol: The Cholesky factor of the covariance.

        Returns:
            SigmaPoints: The sigma points.
        """
        return get_sigma_points(m, chol, self.xi, self.wm, self.wc)


def get_sigma_points(
    m: ArrayLike, chol: ArrayLike, xi: Array, wm: Array, wc: Array
) -> SigmaPoints:
    # TODO: Add docstring here
    sigma_points = jnp.asarray(m) + xi @ jnp.asarray(chol).T
    return SigmaPoints(sigma_points, wm, wc)


def weights(n_dim: int) -> CubatureQuadrature:
    """Computes the weights associated with the spherical cubature method.

    The number of sigma-points is 2 * n_dim.

    Args:
        n_dim: Dimensionality of the problem.

    Returns:
        The quadrature object with the weights and sigma-points.

    References:
        - Särkkä, S. and Svensson, L. (2023). [*Bayesian Filtering and
          Smoothing*](https://doi.org/10.1017/9781108917407), 2nd ed.
          Cambridge University Press.
    """
    wm = jnp.full(2 * n_dim, 1 / (2 * n_dim))
    wc = wm
    xi = jnp.concatenate([jnp.eye(n_dim), -jnp.eye(n_dim)], axis=0) * jnp.sqrt(n_dim)

    return CubatureQuadrature(wm=wm, wc=wc, xi=xi)
