"""Implements associative Gaussian filtering using quadrature."""

from cuthbert.gaussian.moments import non_associative_filter
from cuthbert.gaussian.moments.associative_filter import filter_combine, init_prepare
from cuthbert.gaussian.quadrature.types import (
    GetDynamicsLinearizationParams,
    GetObservationLinearizationParams,
)
from cuthbert.gaussian.types import LinearizedKalmanFilterState
from cuthbertlib.kalman import filtering
from cuthbertlib.linearize import linearize_quadrature
from cuthbertlib.quadrature import Quadrature
from cuthbertlib.types import ArrayLike, ArrayTreeLike, KeyArray

__all__ = ["init_prepare", "filter_prepare", "filter_combine"]


def filter_prepare(
    model_inputs: ArrayTreeLike,
    m0: ArrayLike,
    get_dynamics_params: GetDynamicsLinearizationParams,
    get_observation_params: GetObservationLinearizationParams,
    quadrature: Quadrature,
    key: KeyArray | None = None,
) -> LinearizedKalmanFilterState:
    """Prepare a state for an associative filter step.

    Uses statistical linear regression to linearize the dynamics and observation models with the sigma
    points of `quadrature` and builds the associative filtering element.

    The `state` passed to `get_dynamics_params` and `get_observation_params` is a
    dummy, so it must be ignored: the linearization Gaussians have to be
    pre-defined or extracted from model inputs.

    Args:
        model_inputs: Model inputs.
        m0: The mean vector of the initial state.
            Only used to infer the state shape.
        get_dynamics_params: Function to get dynamics conditional mean and
            (generalised) Cholesky covariance function, and the mean and Cholesky
            covariance factor of the linearization Gaussian, from model inputs.
            The `state` argument must be ignored.
        get_observation_params: Function to get observation conditional mean and
            (generalised) Cholesky covariance function, the mean and Cholesky
            covariance factor of the linearization Gaussian, and the observation,
            from model inputs. The `state` argument must be ignored.
        quadrature: Quadrature rule to use, e.g. from
            `cuthbertlib.quadrature.cubature.weights`.
        key: JAX random key - not used.

    Returns:
        Prepared state for the associative filter.
    """
    dummy_state = non_associative_filter.filter_prepare(model_inputs, m0)
    model_inputs = dummy_state.model_inputs

    dynamics_mean_and_chol_cov_func, dynamics_lin_mean, dynamics_lin_chol_cov = (
        get_dynamics_params(dummy_state, model_inputs)
    )
    F, c, chol_Q = linearize_quadrature(
        dynamics_mean_and_chol_cov_func,
        dynamics_lin_mean,
        dynamics_lin_chol_cov,
        quadrature,
    )

    (
        observation_mean_and_chol_cov_func,
        observation_lin_mean,
        observation_lin_chol_cov,
        y,
    ) = get_observation_params(dummy_state, model_inputs)
    H, d, chol_R = linearize_quadrature(
        observation_mean_and_chol_cov_func,
        observation_lin_mean,
        observation_lin_chol_cov,
        quadrature,
    )

    elem = filtering.associative_params_single(F, c, chol_Q, H, d, chol_R, y)

    return LinearizedKalmanFilterState(
        elem=elem,
        model_inputs=model_inputs,
        mean_prev=dummy_state.mean_prev,
    )
