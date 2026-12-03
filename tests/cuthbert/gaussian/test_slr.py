import itertools

import chex
import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.scipy.stats import multivariate_normal

from cuthbert import filter, smoother
from cuthbert.gaussian import slr
from cuthbert.inference import Filter
from cuthbertlib.kalman.generate import generate_lgssm
from cuthbertlib.quadrature import cubature, gauss_hermite, unscented
from tests.cuthbert.gaussian.test_kalman import std_kalman_filter
from tests.cuthbertlib.kalman.test_smoothing import std_kalman_smoother


@pytest.fixture(scope="module", autouse=True)
def config():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


# Unscented rules are rejected by `build_filter` and `build_smoother` until
# https://github.com/state-space-models/cuthbert/issues/289 is fixed.
QUADRATURES = {
    "cubature": cubature.weights,
    "gauss_hermite": gauss_hermite.weights,
}


def load_slr_inference(
    m0: Array,
    chol_P0: Array,
    Fs: Array,
    cs: Array,
    chol_Qs: Array,
    Hs: Array,
    ds: Array,
    chol_Rs: Array,
    ys: Array,
    quadrature_name: str,
    associative: bool = False,
) -> tuple[Filter, Array]:
    """Builds SLR Kalman filter object and model_inputs for a linear-Gaussian SSM.

    The associative filter cannot use the state, so it linearizes with respect to
    the initial distribution. Statistical linear regression is exact for a linear
    model regardless of the linearization Gaussian.
    """

    def lin_gaussian(state):
        return (m0, chol_P0) if associative else (state.mean, state.chol_cov)

    def dynamics_moments(state, model_inputs):
        def dynamics_mean_and_chol_cov_func(x):
            return Fs[model_inputs - 1] @ x + cs[model_inputs - 1], chol_Qs[
                model_inputs - 1
            ]

        return dynamics_mean_and_chol_cov_func, *lin_gaussian(state)

    def observation_moments(state, model_inputs):
        def observation_mean_and_chol_cov_func(x):
            return (
                Hs[model_inputs - 1] @ x + ds[model_inputs - 1],
                chol_Rs[model_inputs - 1],
            )

        return (
            observation_mean_and_chol_cov_func,
            *lin_gaussian(state),
            ys[model_inputs - 1],
        )

    filter_obj = slr.build_filter(
        m0,
        chol_P0,
        dynamics_moments,
        observation_moments,
        QUADRATURES[quadrature_name](m0.shape[0]),
        associative=associative,
    )
    model_inputs = jnp.arange(len(ys) + 1)
    return filter_obj, model_inputs


seeds = [0, 42, 99, 123, 456]
x_dims = [3]
y_dims = [1, 2]
num_time_steps = [1, 25]

common_params = list(
    itertools.product(seeds, x_dims, y_dims, num_time_steps, QUADRATURES)
)


@pytest.mark.parametrize(
    "seed,x_dim,y_dim,num_time_steps,quadrature_name", common_params
)
def test_offline_filter(seed, x_dim, y_dim, num_time_steps, quadrature_name):
    # Statistical linear regression is exact for a linear-Gaussian state-space model.
    m0, chol_P0, Fs, cs, chol_Qs, Hs, ds, chol_Rs, ys = generate_lgssm(
        seed, x_dim, y_dim, num_time_steps
    )

    if num_time_steps > 1:
        # Set an observation to nan
        ys = ys.at[1, 0].set(jnp.nan)

    slr_filter, model_inputs = load_slr_inference(
        m0, chol_P0, Fs, cs, chol_Qs, Hs, ds, chol_Rs, ys, quadrature_name
    )
    assert not slr_filter.associative

    init_state = slr_filter.init_prepare()
    states = filter(slr_filter, model_inputs[1:], init_state, parallel=False)
    covs = states.chol_cov @ states.chol_cov.transpose(0, 2, 1)

    # Run the standard Kalman filter.
    P0 = chol_P0 @ chol_P0.T
    Qs = chol_Qs @ chol_Qs.transpose(0, 2, 1)
    Rs = chol_Rs @ chol_Rs.transpose(0, 2, 1)
    des_means, des_covs, des_ells = std_kalman_filter(
        m0, P0, Fs, cs, Qs, Hs, ds, Rs, ys
    )

    chex.assert_trees_all_close(
        (states.mean, covs, states.log_normalizing_constant),
        (des_means, des_covs, des_ells),
        rtol=1e-6,
        atol=1e-8,
    )

    # Run the associative filter both sequentially and in parallel.
    associative_filter, _ = load_slr_inference(
        m0,
        chol_P0,
        Fs,
        cs,
        chol_Qs,
        Hs,
        ds,
        chol_Rs,
        ys,
        quadrature_name,
        associative=True,
    )
    assert associative_filter.associative
    associative_init_state = associative_filter.init_prepare()
    for parallel in (False, True):
        associative_states = filter(
            associative_filter,
            model_inputs[1:],
            associative_init_state,
            parallel=parallel,
        )
        associative_covs = associative_states.chol_cov @ (
            associative_states.chol_cov.transpose(0, 2, 1)
        )
        chex.assert_trees_all_close(
            (
                associative_states.mean,
                associative_covs,
                associative_states.log_normalizing_constant,
            ),
            (des_means, des_covs, des_ells),
            rtol=1e-6,
            atol=1e-8,
        )


def _dynamics_fn(x):
    return jnp.array([x[0] + 0.1 * jnp.sin(x[1]), 0.9 * x[1] + 0.1 * jnp.cos(x[0])])


def _observation_fn(x):
    return jnp.array([jnp.sqrt(1.0 + x[0] ** 2 + x[1] ** 2)])


def _std_sigma_point_filter(m0, P0, Q, R, ys, quad):
    """Textbook additive-noise sigma-point Kalman filter in covariance form."""

    def transform(fn, m, P):
        pts = quad.get_sigma_points(m, jnp.linalg.cholesky(P))
        f_pts = jax.vmap(fn)(pts.points)
        f_mean = pts.wm @ f_pts
        f_cov = (f_pts - f_mean).T @ (pts.wc[:, None] * (f_pts - f_mean))
        cross_cov = (pts.points - m).T @ (pts.wc[:, None] * (f_pts - f_mean))
        return f_mean, f_cov, cross_cov

    m, P, ell = m0, P0, 0.0
    means, covs, ells = [], [], []
    for y in ys:
        m, P, _ = transform(_dynamics_fn, m, P)
        P = P + Q

        y_mean, S, C = transform(_observation_fn, m, P)
        S = S + R
        K = jnp.linalg.solve(S, C.T).T
        ell = ell + multivariate_normal.logpdf(y, y_mean, S)
        m = m + K @ (y - y_mean)
        P = P - K @ S @ K.T

        means.append(m)
        covs.append(P)
        ells.append(ell)
    return jnp.stack(means), jnp.stack(covs), jnp.stack(ells)


def _load_nonlinear_inference(chol_Q, chol_R, ys, quad):
    m0 = jnp.array([0.5, -0.3])
    chol_P0 = jnp.array([[0.8, 0.0], [0.2, 0.6]])

    def dynamics_moments(state, model_inputs):
        return (
            lambda x: (_dynamics_fn(x), chol_Q),
            state.mean,
            state.chol_cov,
        )

    def observation_moments(state, model_inputs):
        return (
            lambda x: (_observation_fn(x), chol_R),
            state.mean,
            state.chol_cov,
            ys[model_inputs - 1],
        )

    filter_obj = slr.build_filter(
        m0, chol_P0, dynamics_moments, observation_moments, quad
    )
    return filter_obj, m0, chol_P0, jnp.arange(1, len(ys) + 1)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("quadrature_name", QUADRATURES)
def test_nonlinear_matches_sigma_point_filter(seed, quadrature_name):
    # With additive noise, the statistical linear regression form of the filter is
    # algebraically identical to the textbook sigma-point Kalman filter.
    quad = QUADRATURES[quadrature_name](2)
    chol_Q = jnp.array([[0.3, 0.0], [0.1, 0.2]])
    chol_R = jnp.array([[0.4]])
    ys = 1.0 + jnp.abs(jax.random.normal(jax.random.key(seed), (10, 1)))

    filter_obj, m0, chol_P0, model_inputs = _load_nonlinear_inference(
        chol_Q, chol_R, ys, quad
    )
    states = filter(filter_obj, model_inputs, filter_obj.init_prepare())
    covs = states.chol_cov @ states.chol_cov.transpose(0, 2, 1)

    des_means, des_covs, des_ells = _std_sigma_point_filter(
        m0, chol_P0 @ chol_P0.T, chol_Q @ chol_Q.T, chol_R @ chol_R.T, ys, quad
    )

    # The first filter state is the initial state
    chex.assert_trees_all_close(
        (states.mean[1:], covs[1:], states.log_normalizing_constant[1:]),
        (des_means, des_covs, des_ells),
        rtol=1e-6,
        atol=1e-8,
    )


@pytest.mark.parametrize("quadrature_name", QUADRATURES)
def test_jit_and_grad(quadrature_name):
    quad = QUADRATURES[quadrature_name](2)
    chol_Q = jnp.array([[0.3, 0.0], [0.1, 0.2]])
    ys = 1.0 + jnp.abs(jax.random.normal(jax.random.key(0), (5, 1)))

    def log_likelihood(log_obs_std):
        chol_R = jnp.exp(log_obs_std) * jnp.eye(1)
        filter_obj, _, _, model_inputs = _load_nonlinear_inference(
            chol_Q, chol_R, ys, quad
        )
        states = filter(filter_obj, model_inputs, filter_obj.init_prepare())
        return states.log_normalizing_constant[-1]

    log_obs_std = jnp.array(-1.0)
    value, grad = jax.jit(jax.value_and_grad(log_likelihood))(log_obs_std)
    assert jnp.isfinite(value)
    assert jnp.isfinite(grad)

    eps = 1e-5
    jitted_log_likelihood = jax.jit(log_likelihood)
    finite_diff = (
        jitted_log_likelihood(log_obs_std + eps)
        - jitted_log_likelihood(log_obs_std - eps)
    ) / (2 * eps)
    chex.assert_trees_all_close(grad, finite_diff, rtol=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("quadrature_name", QUADRATURES)
def test_nonlinear_associative_matches_non_associative(seed, quadrature_name):
    # With linearization Gaussians that do not depend on the filter state, the
    # associative and non-associative filters perform the same computation.
    quad = QUADRATURES[quadrature_name](2)
    m0 = jnp.array([0.5, -0.3])
    chol_P0 = jnp.array([[0.8, 0.0], [0.2, 0.6]])
    chol_Q = jnp.array([[0.3, 0.0], [0.1, 0.2]])
    chol_R = jnp.array([[0.4]])
    key_ys, key_lin = jax.random.split(jax.random.key(seed))
    num_time_steps = 10
    ys = 1.0 + jnp.abs(jax.random.normal(key_ys, (num_time_steps, 1)))
    # Distinct linearization means for every time step: index 0 is for the
    # dynamics and index 1 for the observation.
    lin_means = m0 + 0.3 * jax.random.normal(key_lin, (num_time_steps, 2, 2))
    lin_chol_cov = 0.5 * jnp.eye(2)

    def dynamics_moments(state, model_inputs):
        return (
            lambda x: (_dynamics_fn(x), chol_Q),
            lin_means[model_inputs - 1, 0],
            lin_chol_cov,
        )

    def observation_moments(state, model_inputs):
        return (
            lambda x: (_observation_fn(x), chol_R),
            lin_means[model_inputs - 1, 1],
            lin_chol_cov,
            ys[model_inputs - 1],
        )

    model_inputs = jnp.arange(1, num_time_steps + 1)

    def run(associative, parallel):
        filter_obj = slr.build_filter(
            m0,
            chol_P0,
            dynamics_moments,
            observation_moments,
            quad,
            associative=associative,
        )
        states = filter(
            filter_obj, model_inputs, filter_obj.init_prepare(), parallel=parallel
        )
        covs = states.chol_cov @ states.chol_cov.transpose(0, 2, 1)
        return states.mean, covs, states.log_normalizing_constant

    expected = run(associative=False, parallel=False)
    for parallel in (False, True):
        chex.assert_trees_all_close(
            run(associative=True, parallel=parallel),
            expected,
            rtol=1e-6,
            atol=1e-8,
        )


def test_unscented_rejected():
    quad = unscented.weights(2)

    def get_params(state, model_inputs):
        raise NotImplementedError

    with pytest.raises(ValueError, match="Unscented"):
        slr.build_filter(jnp.zeros(2), jnp.eye(2), get_params, get_params, quad)
    with pytest.raises(ValueError, match="Unscented"):
        slr.build_smoother(get_params, quad)


@pytest.mark.parametrize(
    "seed,x_dim,y_dim,num_time_steps,quadrature_name", common_params
)
def test_smoother(seed, x_dim, y_dim, num_time_steps, quadrature_name):
    # Statistical linear regression is exact for a linear-Gaussian state-space model.
    m0, chol_P0, Fs, cs, chol_Qs, Hs, ds, chol_Rs, ys = generate_lgssm(
        seed, x_dim, y_dim, num_time_steps
    )

    slr_filter, model_inputs = load_slr_inference(
        m0, chol_P0, Fs, cs, chol_Qs, Hs, ds, chol_Rs, ys, quadrature_name
    )

    def dynamics_moments(state, model_inputs):
        def dynamics_mean_and_chol_cov_func(x):
            return Fs[model_inputs - 1] @ x + cs[model_inputs - 1], chol_Qs[
                model_inputs - 1
            ]

        return dynamics_mean_and_chol_cov_func, state.mean, state.chol_cov

    slr_smoother = slr.build_smoother(
        dynamics_moments, QUADRATURES[quadrature_name](x_dim), store_gain=True
    )
    assert slr_smoother.associative

    # Run the filter and the standard Kalman smoother.
    filt_states = filter(slr_filter, model_inputs[1:], slr_filter.init_prepare())
    filt_covs = filt_states.chol_cov @ filt_states.chol_cov.transpose(0, 2, 1)
    Qs = chol_Qs @ chol_Qs.transpose(0, 2, 1)
    (des_means, des_covs), des_cross_covs = std_kalman_smoother(
        filt_states.mean, filt_covs, Fs, cs, Qs
    )

    for parallel in (False, True):
        smoother_states = smoother(
            slr_smoother, filt_states, model_inputs, parallel=parallel
        )
        covs = smoother_states.chol_cov @ smoother_states.chol_cov.transpose(0, 2, 1)
        cross_covs = smoother_states.gain[:-1] @ covs[1:]
        chex.assert_trees_all_close(
            (smoother_states.mean, covs, cross_covs),
            (des_means, des_covs, des_cross_covs),
            rtol=1e-6,
            atol=1e-8,
        )

        default_mi = smoother(slr_smoother, filt_states, parallel=parallel)
        chex.assert_trees_all_close(default_mi, smoother_states, rtol=1e-10)


def _std_sigma_point_smoother(filt_means, filt_covs, Q, quad):
    """Textbook additive-noise sigma-point Rauch-Tung-Striebel smoother."""

    def body(carry, inp):
        smooth_m, smooth_P = carry
        m, P = inp
        pts = quad.get_sigma_points(m, jnp.linalg.cholesky(P))
        f_pts = jax.vmap(_dynamics_fn)(pts.points)
        pred_m = pts.wm @ f_pts
        pred_P = (f_pts - pred_m).T @ (pts.wc[:, None] * (f_pts - pred_m)) + Q
        cross_cov = (pts.points - m).T @ (pts.wc[:, None] * (f_pts - pred_m))
        gain = jnp.linalg.solve(pred_P, cross_cov.T).T
        smooth_m = m + gain @ (smooth_m - pred_m)
        smooth_P = P + gain @ (smooth_P - pred_P) @ gain.T
        return (smooth_m, smooth_P), (smooth_m, smooth_P)

    _, (means, covs) = jax.lax.scan(
        body,
        (filt_means[-1], filt_covs[-1]),
        (filt_means[:-1], filt_covs[:-1]),
        reverse=True,
    )
    means = jnp.concatenate([means, filt_means[-1:]])
    covs = jnp.concatenate([covs, filt_covs[-1:]])
    return means, covs


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("quadrature_name", QUADRATURES)
def test_nonlinear_smoother_matches_sigma_point_smoother(seed, quadrature_name):
    # With additive noise and linearization with respect to the filtering
    # distribution, the SLR smoother is algebraically identical to the textbook
    # sigma-point Rauch-Tung-Striebel smoother.
    quad = QUADRATURES[quadrature_name](2)
    chol_Q = jnp.array([[0.3, 0.0], [0.1, 0.2]])
    chol_R = jnp.array([[0.4]])
    ys = 1.0 + jnp.abs(jax.random.normal(jax.random.key(seed), (10, 1)))

    filter_obj, _, _, model_inputs = _load_nonlinear_inference(chol_Q, chol_R, ys, quad)
    filt_states = filter(filter_obj, model_inputs, filter_obj.init_prepare())
    filt_covs = filt_states.chol_cov @ filt_states.chol_cov.transpose(0, 2, 1)

    def dynamics_moments(state, model_inputs):
        return lambda x: (_dynamics_fn(x), chol_Q), state.mean, state.chol_cov

    smoother_obj = slr.build_smoother(dynamics_moments, quad)
    des_means, des_covs = _std_sigma_point_smoother(
        filt_states.mean, filt_covs, chol_Q @ chol_Q.T, quad
    )

    for parallel in (False, True):
        smoother_states = smoother(smoother_obj, filt_states, parallel=parallel)
        covs = smoother_states.chol_cov @ smoother_states.chol_cov.transpose(0, 2, 1)
        chex.assert_trees_all_close(
            (smoother_states.mean, covs),
            (des_means, des_covs),
            rtol=1e-6,
            atol=1e-8,
        )
