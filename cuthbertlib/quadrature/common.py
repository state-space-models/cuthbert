"""Common types and protocols for quadrature."""

from typing import NamedTuple, Protocol, Self, runtime_checkable

import jax.numpy as jnp

from cuthbertlib.linalg import tria
from cuthbertlib.types import Array, ArrayLike

__all__ = ["SigmaPoints", "Quadrature"]


class SigmaPoints(NamedTuple):
    """Represents integration (quadrature) sigma points as a collection of points.

    Weights correspond to mean and covariance calculations.

    Attributes:
        points: The sigma points.
        wm: The mean weights.
        wc: The covariance weights.

    Methods:
        mean: Computes the mean of the sigma points.
        covariance: Computes the cross-covariance with other sigma points.
        sqrt: Computes a square root of the covariance matrix of the sigma points.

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
        return jnp.dot(self.wm, self.points)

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

    @property
    def sqrt(self) -> Array:
        """Computes the square root of the covariance matrix of the sigma points.

        Returns:
            The square root of the covariance matrix.
        """
        sqrt = jnp.sqrt(self.wc[:, None]) * (self.points - self.mean[None, :])
        sqrt = tria(sqrt.T)
        return sqrt


@runtime_checkable
class Quadrature(Protocol):
    """Protocol for quadrature methods."""

    def get_sigma_points(self, m: ArrayLike, chol: ArrayLike) -> SigmaPoints:
        """Get the sigma points.

        Args:
            m: The mean.
            chol: The Cholesky factor of the covariance.

        Returns:
            SigmaPoints: The sigma points.
        """
        ...
