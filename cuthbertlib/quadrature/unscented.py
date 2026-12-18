"""Implements unscented quadrature."""

import jax.numpy as jnp

from cuthbertlib.quadrature.types import Quadrature


def weights(
    n_dim: int, alpha: float = 0.5, beta: float = 2.0, kappa: float | None = None
) -> Quadrature:
    """Builds the unscented transform quadrature rule.

    The rule has 2 * n_dim + 1 sigma points. It generalizes the cubature rule, which
    is the special case `alpha=1.0`, `beta=0.0`, `kappa=0.0` with the central point
    given zero weight.

    Args:
        n_dim: Dimension of the space.
        alpha: Spread of the sigma points around the mean. Defaults to 0.5.
        beta: Correction to the central covariance weight. Defaults to 2.0.
        kappa: Secondary scaling parameter. Defaults to 3 + n_dim.

    Returns:
        The quadrature rule.

    References:
        - Wan, E. A. and van der Merwe, R. (2000). [*The Unscented Kalman Filter
          for Nonlinear Estimation*](https://doi.org/10.1109/ASSPCC.2000.882463).
          IEEE Adaptive Systems for Signal Processing, Communications, and
          Control Symposium.
    """
    if kappa is None:
        kappa = 3.0 + n_dim

    lamda = alpha**2 * (n_dim + kappa) - n_dim
    wm = jnp.full(2 * n_dim + 1, 1 / (2 * (n_dim + lamda)))
    wm = wm.at[0].set(lamda / (n_dim + lamda))
    wc = wm.at[0].add(1 - alpha**2 + beta)
    eye = jnp.eye(n_dim)
    xi = jnp.sqrt(n_dim + lamda) * jnp.concatenate([jnp.zeros((1, n_dim)), eye, -eye])
    return Quadrature(wm=wm, wc=wc, xi=xi)
