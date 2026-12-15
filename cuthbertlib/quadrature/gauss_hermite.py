"""Implements Gauss-Hermite quadrature."""

from itertools import product
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from cuthbertlib.quadrature import cubature
from cuthbertlib.quadrature.common import SigmaPoints
from cuthbertlib.types import Array, ArrayLike

__all__ = ["weights", "GaussHermiteQuadrature"]


class GaussHermiteQuadrature(NamedTuple):
    """Gauss-Hermite quadrature.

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
        return cubature.get_sigma_points(m, chol, self.xi, self.wm, self.wc)


def weights(n_dim: int, order: int = 3) -> GaussHermiteQuadrature:
    """Computes the weights associated with the Gauss-Hermite quadrature method.

    The Hermite polynomial is in the probabilist's version.

    Args:
        n_dim: Dimensionality of the problem.
        order: The order of Hermite polynomial. Defaults to 3.

    Returns:
        The quadrature object with the weights and sigma-points.

    References:
        - Särkkä, S. and Svensson, L. (2023). [*Bayesian Filtering and
          Smoothing*](https://doi.org/10.1017/9781108917407), 2nd ed.
          Cambridge University Press.
    """
    x, w = hermegauss(order)
    xn = np.array(list(product(*(x,) * n_dim)))
    wn = np.prod(np.array(list(product(*(w,) * n_dim))), 1)
    wn /= np.sqrt(2 * np.pi) ** n_dim
    xn, wn = jnp.asarray(xn), jnp.asarray(wn)
    return GaussHermiteQuadrature(wm=wn, wc=wn, xi=xn)
