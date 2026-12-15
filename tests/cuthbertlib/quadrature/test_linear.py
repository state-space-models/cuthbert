import chex
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
from absl.testing import parameterized

from cuthbertlib.quadrature import cubature, gauss_hermite
from cuthbertlib.quadrature.linearize import conditional_moments, functional
from tests.cuthbertlib.quadrature.utils import RULES, random_chol

QUADRATURES = [
    RULES[rule][0] for rule in ("cubature", "unscented_alpha1", "gauss_hermite")
]


def random_problem(dim_x, dim_y, seed=0):
    """A Gaussian N(m, P) and a random affine map x -> A x + b."""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=dim_x).astype(np.float32)
    A = rng.normal(size=(dim_y, dim_x)).astype(np.float32)
    b = rng.normal(size=dim_y).astype(np.float32)
    return m, random_chol(rng, dim_x), A, b, random_chol(rng, dim_y)


def affine_noise_factor(dim_x, dim_y, dim_noise, seed=0):
    """A noise factor C(x) = C_0 + sum_j x_j C_j of shape (dim_y, dim_noise)."""
    rng = np.random.default_rng(seed + 1)
    C0 = rng.normal(size=(dim_y, dim_noise)).astype(np.float32)
    Cs = rng.normal(size=(dim_x, dim_y, dim_noise)).astype(np.float32)

    def chol_cov_fn(x):
        return C0 + jnp.einsum("j,jab->ab", x, Cs)

    def expected_noise_cov(m, P):
        # E[C(X) C(X)^T] for X ~ N(m, P): a degree-2 polynomial in X.
        Cm = chol_cov_fn(m)
        return Cm @ Cm.T + jnp.einsum("jk,jab,kcb->ac", P, Cs, Cs)

    return chol_cov_fn, expected_noise_cov


def nonlinear_1d(scale, mean, chol):
    """Y | x ~ N(scale * x^2, 0.2 + x^2) and X ~ N(mean, chol^2), by Gauss-Hermite.

    Returns A, b and Q as scalars. Gauss-Hermite of order 3
    is exact here, since every expectation involved is of degree at most 4.
    """
    A, b, chol_Q = conditional_moments(
        lambda x: (scale * x**2, jnp.sqrt(0.2 + x**2).reshape(1, 1)),
        jnp.array([mean]),
        jnp.array([[chol]]),
        gauss_hermite.weights(1),
    )
    return A[0, 0], b[0], (chol_Q @ chol_Q.T)[0, 0]


def nonlinear_1d_expected(scale, mean, chol):
    var = chol**2
    return (
        2 * scale * mean,
        scale * (var - mean**2),
        2 * scale**2 * var**2 + 0.2 + mean**2 + var,
    )


class TestLinearize(chex.TestCase):
    @parameterized.parameters(QUADRATURES)
    def test_generalized_sqrt(self, weights):
        factor = jnp.array([[1.0, 1.0], [0.0, 1.0]])
        A, b, chol_Q = conditional_moments(
            lambda x: (x, jnp.eye(2)),
            jnp.zeros(2),
            factor,
            weights(2),
        )
        npt.assert_allclose(A, jnp.eye(2), atol=1e-6)
        npt.assert_allclose(b, jnp.zeros(2), atol=1e-6)
        npt.assert_allclose(chol_Q @ chol_Q.T, jnp.eye(2), atol=1e-6)

    @parameterized.product(weights=QUADRATURES, noise_std=[[0.0, 1.0], [1e-4, 2e-4]])
    def test_singular_and_small_noise_sqrt(self, weights, noise_std):
        noise_factor = jnp.diag(jnp.array(noise_std, dtype=jnp.float32))
        _, _, chol_Q = conditional_moments(
            lambda x: (x, noise_factor),
            jnp.zeros(2, dtype=jnp.float32),
            jnp.eye(2, dtype=jnp.float32),
            weights(2),
        )
        npt.assert_allclose(
            chol_Q @ chol_Q.T, noise_factor @ noise_factor.T, rtol=1e-5, atol=1e-12
        )

    def test_nonlinear_jit_and_grad(self):
        args = (1.2, 0.3, 0.8)  # scale, mean, chol
        value = jax.jit(nonlinear_1d)(*args)
        jacobian = jax.jit(jax.jacrev(nonlinear_1d, argnums=(0, 1, 2)))(*args)
        npt.assert_allclose(value, nonlinear_1d_expected(*args), rtol=1e-5)
        expected_jacobian = jax.jacrev(nonlinear_1d_expected, argnums=(0, 1, 2))(*args)
        npt.assert_allclose(jacobian, expected_jacobian, rtol=1e-5, atol=1e-6)

    def test_float64(self):
        args = (1.2, 0.3, 0.8)
        with jax.enable_x64(True):
            value = nonlinear_1d(*args)
            for v in value:
                assert v.dtype == jnp.float64
            npt.assert_allclose(value, nonlinear_1d_expected(*args), rtol=1e-12)

    def test_functional(self):
        dim_x, dim_y = 3, 2
        m, chol_P, A, b, chol_Q = random_problem(dim_x, dim_y)

        F, c, R = functional(
            lambda x: A @ x + b, chol_Q, m, chol_P, cubature.weights(dim_x)
        )

        npt.assert_allclose(F, A, atol=1e-4)
        npt.assert_allclose(c, b, atol=1e-4)
        npt.assert_allclose(R @ R.T, chol_Q @ chol_Q.T, atol=1e-4)

    @parameterized.product(
        quadrature=QUADRATURES, dims=[(1, 1, 1), (1, 3, 2), (3, 2, 4)]
    )
    def test_conditional(self, quadrature, dims):
        # Linear mean, and a state-dependent noise factor that is not square
        # unless dim_y == dim_noise.
        dim_x, dim_y, dim_noise = dims
        m, chol_P, A, b, _ = random_problem(dim_x, dim_y)
        chol_cov_fn, expected_noise_cov = affine_noise_factor(dim_x, dim_y, dim_noise)

        with jax.debug_nans():
            F, c, R = conditional_moments(
                lambda x: (A @ x + b, chol_cov_fn(x)), m, chol_P, quadrature(dim_x)
            )

        npt.assert_allclose(F, A, atol=1e-4)
        npt.assert_allclose(c, b, atol=1e-4)
        npt.assert_allclose(
            R @ R.T, expected_noise_cov(m, chol_P @ chol_P.T), rtol=1e-4, atol=1e-4
        )
