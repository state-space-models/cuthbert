r"""Gaussian filtering using quadrature.

Takes a user provided conditional `mean` and `chol_cov` functions to define a
conditionally linear-Gaussian state space model.

I.e., we approximate conditional densities as

$$
p(y \mid x) \approx N(y \mid \mathrm{mean}(x), \mathrm{chol\_cov}(x) @ \mathrm{chol\_cov}(x)^\top).
$$

Unlike the linearized moments Kalman filter, which linearizes `mean` around a
single point with a Jacobian, this filter uses statistical linear
regression (SLR): the best linear-Gaussian approximation in expectation under a Gaussian
over $x$, with expectations computed by a sigma-point quadrature rule. Choosing the
rule from `cuthbertlib.quadrature` recovers the cubature, Gauss-Hermite
and unscented Kalman filters.

Parallelism via `associative_scan` is supported, but requires the `state` argument
to be ignored in `get_dynamics_params` and `get_observation_params`.
I.e. the linearization Gaussians are pre-defined or extracted from model inputs.

References:
    - Simo Särkkä and Lennart Svensson (2023). *Bayesian Filtering and Smoothing*,
        2nd edition, Cambridge University Press. Section 9.5.
"""

from functools import partial

from cuthbert.gaussian.quadrature import associative_filter, non_associative_filter
from cuthbert.gaussian.quadrature.types import (
    GetDynamicsLinearizationParams,
    GetObservationLinearizationParams,
)
from cuthbert.inference import Filter
from cuthbertlib.quadrature import Quadrature
from cuthbertlib.types import ArrayLike


def build_filter(
    m0: ArrayLike,
    chol_P0: ArrayLike,
    get_dynamics_params: GetDynamicsLinearizationParams,
    get_observation_params: GetObservationLinearizationParams,
    quadrature: Quadrature,
    associative: bool = False,
) -> Filter:
    """Build a Gaussian inference filter using quadrature.

    The Gaussians that the models are linearized with respect to are returned by
    `get_dynamics_params` and `get_observation_params`.

    If `associative` is True the linearization Gaussians must be pre-defined or
    extracted from model inputs. The `state` argument should be ignored in
    `get_dynamics_params` and `get_observation_params`.

    If `associative` is False the linearization Gaussians can be extracted from the
    state, typically as `(state.mean, state.chol_cov)`, i.e. the previous filter
    state for the dynamics and the predict state for the observation.

    The Cholesky factors of the linearization Gaussians must be invertible. In
    particular, a deterministic initial state (`chol_P0` of zeros) is not supported
    when linearizing with respect to the filter state.

    Args:
        m0: The mean vector of the initial state.
        chol_P0: The generalized Cholesky factor of the initial covariance.
        get_dynamics_params: Function to get dynamics conditional mean and
            (generalised) Cholesky covariance function, and the mean and Cholesky
            covariance factor of the linearization Gaussian, from the previous
            filter state and model inputs.
        get_observation_params: Function to get observation conditional mean and
            (generalised) Cholesky covariance function, the mean and Cholesky
            covariance factor of the linearization Gaussian, and the observation,
            from the predict state and model inputs.
        quadrature: Quadrature rule for the state dimension, e.g.
            `cuthbertlib.quadrature.cubature.weights(n_dim)`. Note that the number
            of sigma points of Gauss-Hermite rules grows exponentially with the
            state dimension.
        associative: If True, then the filter is suitable for associative scan, but
            assumes that the `state` is ignored in `get_dynamics_params` and
            `get_observation_params`.
            If False, then the filter is suitable for non-associative scan, but
            the user is free to use the `state` to extract the linearization
            Gaussians.

    Returns:
        Filter object.
    """
    if associative:
        return Filter(
            init_prepare=partial(
                associative_filter.init_prepare, m0=m0, chol_P0=chol_P0
            ),
            filter_prepare=partial(
                associative_filter.filter_prepare,
                m0=m0,
                get_dynamics_params=get_dynamics_params,
                get_observation_params=get_observation_params,
                quadrature=quadrature,
            ),
            filter_combine=associative_filter.filter_combine,
            associative=True,
        )
    return Filter(
        init_prepare=partial(
            non_associative_filter.init_prepare, m0=m0, chol_P0=chol_P0
        ),
        filter_prepare=partial(non_associative_filter.filter_prepare, m0=m0),
        filter_combine=partial(
            non_associative_filter.filter_combine,
            get_dynamics_params=get_dynamics_params,
            get_observation_params=get_observation_params,
            quadrature=quadrature,
        ),
        associative=False,
    )
