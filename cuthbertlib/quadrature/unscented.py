"""Implements unscented quadrature."""

from typing import NamedTuple

import jax.numpy as jnp

from cuthbertlib.quadrature.common import SigmaPoints
from cuthbertlib.types import Array, ArrayLike

__all__ = ["weights", "UnscentedQuadrature"]


class UnscentedQuadrature(NamedTuple):
    """Unscented quadrature.

    Attributes:
        wm: The mean weights.
        wc: The covariance weights.
        lamda: The lambda parameter.
    """

    wm: Array
    wc: Array
    lamda: float

    def get_sigma_points(self, m: ArrayLike, chol: ArrayLike) -> SigmaPoints:
        """Get the sigma points.

        Args:
            m: The mean.
            chol: The Cholesky factor of the covariance.

        Returns:
            SigmaPoints: The sigma points.
        """
        m = jnp.asarray(m)
        chol = jnp.asarray(chol)

        n_dim = m.shape[0]
        scaled_chol = jnp.sqrt(n_dim + self.lamda) * chol

        zeros = jnp.zeros((1, n_dim))
        sigma_points = m[None, :] + jnp.concatenate(
            [zeros, scaled_chol.T, -scaled_chol.T], axis=0
        )
        return SigmaPoints(sigma_points, self.wm, self.wc)


def weights(
    n_dim: int, alpha: float = 0.5, beta: float = 2.0, kappa: float | None = None
) -> UnscentedQuadrature:
    """Computes the weights associated with the unscented cubature method.

    The number of sigma-points is 2 * n_dim.
    This method is also known as the Unscented Transform, and generalizes the
    `cubature.py` weights: the cubature method is a special case of the unscented
    for the parameters `alpha=1.0`, `beta=0.0`, `kappa=0.0`.

    Args:
        n_dim: Dimension of the space.
        alpha: Parameter of the unscented transform, default is 0.5.
        beta: Parameter of the unscented transform, default is 2.0.
        kappa: Parameter of the unscented transform, default is 3 + n_dim.

    Returns:
        UnscentedQuadrature: The quadrature object with the weights and sigma-points.

    References:
        - Wan, E. A. and van der Merwe, R. (2000). [*The Unscented Kalman Filter
          for Nonlinear Estimation*](https://groups.seas.harvard.edu/courses/cs281/papers/unscented.pdf).
          IEEE Adaptive Systems for Signal Processing, Communications, and
          Control Symposium.
    """
    if kappa is None:
        kappa = 3.0 + n_dim

    lamda = alpha**2 * (n_dim + kappa) - n_dim
    wm = jnp.full(2 * n_dim + 1, 1 / (2 * (n_dim + lamda)))
    wm = wm.at[0].set(lamda / (n_dim + lamda))
    wc = wm.at[0].add(1 - alpha**2 + beta)
    return UnscentedQuadrature(wm=wm, wc=wc, lamda=lamda)
