"""Implements Gauss-Hermite quadrature."""

from itertools import product

import jax.numpy as jnp
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from cuthbertlib.quadrature.types import Quadrature


def weights(n_dim: int, order: int = 3) -> Quadrature:
    """Builds the Gauss-Hermite quadrature rule.

    The rule is the tensor product of the one-dimensional rule with the roots of the
    probabilists' Hermite polynomial of degree `order`, and has `order ** n_dim`
    sigma points.

    Args:
        n_dim: Dimension of the space.
        order: Number of points per dimension. Defaults to 3.

    Returns:
        The quadrature rule.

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
    return Quadrature(wm=wn, wc=wn, xi=xn)
