import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cuthbertlib.linearize import linearize_quadrature
from cuthbertlib.quadrature import (
    conditional_moments,
    cubature,
    gauss_hermite,
    unscented,
)


@pytest.fixture(scope="module", autouse=True)
def config():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


QUADRATURES = {
    "cubature": cubature.weights,
    "unscented": unscented.weights,
    "gauss_hermite": gauss_hermite.weights,
}

# Square root mode gives the wrong linearized noise covariance for the unscented
# weights. Remove once https://github.com/state-space-models/cuthbert/issues/289 is
# fixed; strict, so the suite fails as soon as these start passing.
UNSCENTED_XFAIL = pytest.mark.xfail(strict=True, reason="Unscented weights, see #289")
EXACT_QUADRATURES = [
    pytest.param(name, marks=UNSCENTED_XFAIL) if name == "unscented" else name
    for name in QUADRATURES
]


def _random_chol(rng, dim):
    chol = rng.random((dim, dim)) + np.eye(dim)
    chol[np.triu_indices(dim, 1)] = 0
    return chol


@pytest.mark.parametrize("dim_x", [1, 3])
@pytest.mark.parametrize("dim_y", [1, 2])
@pytest.mark.parametrize("seed", [0, 42])
@pytest.mark.parametrize("quadrature_name", EXACT_QUADRATURES)
def test_linear_conditional(dim_x, dim_y, seed, quadrature_name):
    # Statistical linear regression is exact for a linear-Gaussian conditional,
    # regardless of the Gaussian it is computed with respect to.
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((dim_y, dim_x))
    d = rng.standard_normal(dim_y)
    chol_R = _random_chol(rng, dim_y)
    m = rng.standard_normal(dim_x)
    chol_cov = _random_chol(rng, dim_x)

    def mean_and_chol_cov(x):
        return H @ x + d, jnp.asarray(chol_R)

    H_lin, d_lin, chol_R_lin = linearize_quadrature(
        mean_and_chol_cov, m, chol_cov, QUADRATURES[quadrature_name](dim_x)
    )

    chex.assert_trees_all_close(
        (H_lin, d_lin, chol_R_lin @ chol_R_lin.T),
        (H, d, chol_R @ chol_R.T),
        rtol=1e-8,
        atol=1e-10,
    )


@pytest.mark.parametrize("quadrature_name", QUADRATURES)
def test_matches_conditional_moments(quadrature_name):
    # For a nonlinear conditional, the result is the square root mode output of
    # conditional_moments.
    def mean_fn(x):
        return jnp.array([jnp.sin(x[0]) + x[1] ** 2, jnp.exp(0.3 * x[1])])

    def chol_fn(x):
        return jnp.array([[0.5 + 0.1 * x[0] ** 2, 0.0], [0.2, 0.4]])

    m = jnp.array([0.3, -0.5])
    chol_cov = jnp.array([[0.7, 0.0], [0.1, 0.5]])
    quad = QUADRATURES[quadrature_name](2)

    H, d, chol_Q = linearize_quadrature(
        lambda x: (mean_fn(x), chol_fn(x)), m, chol_cov, quad
    )
    des_H, des_d, des_chol_Q = conditional_moments(
        mean_fn, chol_fn, m, chol_cov, quad, mode="sqrt"
    )

    chex.assert_trees_all_close((H, d, chol_Q), (des_H, des_d, des_chol_Q))
