"""Implements cubature quadrature."""

import jax.numpy as jnp

from cuthbertlib.quadrature.types import Quadrature


def weights(n_dim: int) -> Quadrature:
    """Builds the spherical cubature quadrature rule.

    The rule has 2 * n_dim sigma points.

    Args:
        n_dim: Dimension of the space.

    Returns:
        The quadrature rule.

    References:
        - Särkkä, S. and Svensson, L. (2023). [*Bayesian Filtering and
          Smoothing*](https://doi.org/10.1017/9781108917407), 2nd ed.
          Cambridge University Press.
    """
    wm = jnp.full(2 * n_dim, 1 / (2 * n_dim))
    xi = jnp.concatenate([jnp.eye(n_dim), -jnp.eye(n_dim)], axis=0) * jnp.sqrt(n_dim)
    return Quadrature(wm=wm, wc=wm, xi=xi)
