"""Types for quadrature."""

from typing import NamedTuple, Self

import jax.numpy as jnp

from cuthbertlib.types import Array, ArrayLike


class SigmaPoints(NamedTuple):
    """Weighted sigma points of a quadrature rule for a Gaussian distribution.

    Means are computed with the weights `wm` and covariances with the weights `wc`.

    Attributes:
        points: The sigma points, of shape `(n_points, n_dim)`.
        wm: The mean weights, of shape `(n_points,)`.
        wc: The covariance weights, of shape `(n_points,)`.

    References:
        - Särkkä, S. and Svensson, L. (2023). [*Bayesian Filtering and
          Smoothing*](https://doi.org/10.1017/9781108917407), 2nd ed.
          Cambridge University Press.
    """

    points: Array
    wm: Array
    wc: Array

    @property
    def mean(self) -> Array:
        """Computes the mean of the sigma points.

        Returns:
            The mean of the sigma points.
        """
        return self.wm @ self.points

    def covariance(self, other: Self) -> Array:
        """Computes the cross-covariance between these sigma points and `other`.

        Args:
            other: Sigma points at the same quadrature nodes, for example the
                images of these points under a function. The covariance weights of
                `self` are used.

        Returns:
            The cross-covariance matrix.
        """
        deviations = (self.points - self.mean).T * self.wc
        return deviations @ (other.points - other.mean)


class Quadrature(NamedTuple):
    r"""A Gaussian quadrature rule, given by weighted unit sigma points.

    The unit sigma points $\xi_i$ are given for a standard normal distribution.
    Every rule in this package (cubature, Gauss-Hermite, unscented) is of this
    form, and is built by the `weights` function of its module. A custom rule can be
    constructed directly.

    Attributes:
        wm: The mean weights, of shape `(n_points,)`.
        wc: The covariance weights, of shape `(n_points,)`.
        xi: The unit sigma points, of shape `(n_points, n_dim)`.
    """

    wm: Array
    wc: Array
    xi: Array

    def get_sigma_points(self, m: ArrayLike, chol: ArrayLike) -> SigmaPoints:
        r"""Shifts and scales the unit sigma points to a Gaussian distribution.

        Each unit point $\xi_i$ is mapped to $m + L \xi_i$, where $L$ is the
        Cholesky factor `chol`.

        Args:
            m: The mean, of shape `(n_dim,)`.
            chol: A (generalised) Cholesky factor of the covariance, of shape
                `(n_dim, n_dim)`.

        Returns:
            The sigma points of $N(m, L L^\top)$, with the weights of the rule.
        """
        sigma_points = jnp.asarray(m) + self.xi @ jnp.asarray(chol).T
        return SigmaPoints(sigma_points, self.wm, self.wc)
