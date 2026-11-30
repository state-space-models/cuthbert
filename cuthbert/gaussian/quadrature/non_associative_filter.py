"""Implements the non-associative quadrature Kalman filter."""

from cuthbert.gaussian.moments.non_associative_filter import (
    filter_prepare,
    init_prepare,
)
from cuthbert.gaussian.quadrature.types import (
    GetDynamicsQuadrature,
    GetObservationQuadrature,
)
from cuthbert.gaussian.types import LinearizedKalmanFilterState
from cuthbert.gaussian.utils import linearized_kalman_filter_state_dummy_elem
from cuthbertlib.kalman import filtering
from cuthbertlib.linearize import linearize_quadrature
from cuthbertlib.quadrature import Quadrature

# init_prepare and filter_prepare do not depend on the linearization method, so the
# linearized moments ones are reused as is.
__all__ = ["init_prepare", "filter_prepare", "filter_combine"]


def filter_combine(
    state_1: LinearizedKalmanFilterState,
    state_2: LinearizedKalmanFilterState,
    get_dynamics_params: GetDynamicsQuadrature,
    get_observation_params: GetObservationQuadrature,
    quadrature: Quadrature,
) -> LinearizedKalmanFilterState:
    """Combine previous filter state with state prepared with latest model inputs.

    Applies quadrature Kalman predict + filter update, with the dynamics and
    observation models statistically linearized using the sigma points of
    `quadrature`.
    The Cholesky factor of each linearization Gaussian must be invertible.
    Not suitable for associative scan.

    Args:
        state_1: State from previous time step.
        state_2: State prepared (only access model_inputs attribute).
        get_dynamics_params: Function to get dynamics conditional mean and
            (generalised) Cholesky covariance function, and the mean and Cholesky
            covariance factor of the linearization Gaussian, from the previous
            filter state and model inputs.
        get_observation_params: Function to get observation conditional mean and
            (generalised) Cholesky covariance function, the mean and Cholesky
            covariance factor of the linearization Gaussian, and the observation,
            from the predict state and model inputs.
        quadrature: Quadrature rule for the state dimension, e.g. from
            `cuthbertlib.quadrature.cubature.weights`.

    Returns:
        Predicted and updated quadrature Kalman filter state.
            Contains mean, chol_cov (generalised Cholesky factor of covariance)
            and log_normalizing_constant.
    """
    dynamics_mean_and_chol_cov_func, dynamics_lin_mean, dynamics_lin_chol_cov = (
        get_dynamics_params(state_1, state_2.model_inputs)
    )
    F, c, chol_Q = linearize_quadrature(
        dynamics_mean_and_chol_cov_func,
        dynamics_lin_mean,
        dynamics_lin_chol_cov,
        quadrature,
    )

    predict_mean, predict_chol_cov = filtering.predict(
        state_1.mean, state_1.chol_cov, F, c, chol_Q
    )
    predict_state = linearized_kalman_filter_state_dummy_elem(
        mean=predict_mean,
        chol_cov=predict_chol_cov,
        log_normalizing_constant=state_1.log_normalizing_constant,
        model_inputs=state_2.model_inputs,
        mean_prev=state_1.mean,
    )

    (
        observation_mean_and_chol_cov_func,
        observation_lin_mean,
        observation_lin_chol_cov,
        y,
    ) = get_observation_params(predict_state, state_2.model_inputs)
    H, d, chol_R = linearize_quadrature(
        observation_mean_and_chol_cov_func,
        observation_lin_mean,
        observation_lin_chol_cov,
        quadrature,
    )

    (update_mean, update_chol_cov), log_normalizing_constant = filtering.update(
        predict_mean, predict_chol_cov, H, d, chol_R, y
    )

    return linearized_kalman_filter_state_dummy_elem(
        mean=update_mean,
        chol_cov=update_chol_cov,
        log_normalizing_constant=state_1.log_normalizing_constant
        + log_normalizing_constant,
        model_inputs=state_2.model_inputs,
        mean_prev=state_1.mean,
    )
