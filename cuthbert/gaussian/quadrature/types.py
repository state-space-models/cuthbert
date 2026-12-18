"""Provides types for the quadrature-based linearization of Gaussian state-space models."""

from typing import Protocol

from cuthbert.gaussian.types import LinearizedKalmanFilterState
from cuthbertlib.linearize.moments import MeanAndCholCovFunc
from cuthbertlib.types import Array, ArrayTreeLike


class GetDynamicsLinearizationParams(Protocol):
    """Protocol for extracting the dynamics specifications."""

    def __call__(
        self,
        state: LinearizedKalmanFilterState,
        model_inputs: ArrayTreeLike,
    ) -> tuple[MeanAndCholCovFunc, Array, Array]:
        """Get dynamics conditional mean and chol_cov function and linearization Gaussian.

        The linearization Gaussian is the distribution over the previous state that
        is used to linearize the dynamics. Typically this is
        the previous filtering distribution, `(state.mean, state.chol_cov)`.

        For the associative filter, `state` is not the previous filtering
        distribution and must be ignored. The smoother receives the filter state at
        time t and supports `associative_scan` either way.

        Args:
            state: NamedTuple containing `mean`, `chol_cov` and `mean_prev` attributes.
            model_inputs: Model inputs.

        Returns:
            Tuple with dynamics conditional mean and generalised Cholesky covariance
                function, and the mean and Cholesky covariance factor of the
                linearization Gaussian.
        """
        ...


class GetObservationLinearizationParams(Protocol):
    """Protocol for extracting the observation specifications."""

    def __call__(
        self, state: LinearizedKalmanFilterState, model_inputs: ArrayTreeLike
    ) -> tuple[MeanAndCholCovFunc, Array, Array, Array]:
        """Get conditional mean and chol_cov function, linearization Gaussian and observation.

        The linearization Gaussian is the distribution over the current state that
        is used to linearize the observation model. Typically
        this is the predictive distribution, `(state.mean, state.chol_cov)`.

        `associative_scan` is only supported when `state` is ignored.

        Args:
            state: NamedTuple containing `mean`, `chol_cov` and `mean_prev` attributes.
            model_inputs: Model inputs.

        Returns:
            Tuple with conditional mean and chol_cov function, the mean and Cholesky
                covariance factor of the linearization Gaussian, and the observation.
        """
        ...
