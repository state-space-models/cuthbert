"""Tests of the quadrature rules themselves, independent of linearization."""

import itertools

import numpy as np
import numpy.testing as npt
import pytest

from cuthbertlib.quadrature import gauss_hermite
from tests.cuthbertlib.quadrature.utils import RULES, random_chol

DIMENSIONS = [1, 2, 3]


def standard_normal_moment(exponents):
    """E[prod_j Z_j^k_j] for Z ~ N(0, I): the product of (k_j - 1)!! over even k_j."""
    k = np.asarray(exponents)
    if np.any(k % 2):
        return 0.0
    return float(np.prod([np.prod(np.arange(kj - 1, 0, -2)) for kj in k]))


def monomial_exponents(n_dim, max_degree, total=True):
    """Exponent tuples of the monomials in `n_dim` variables.

    With `total`, the monomials of total degree at most `max_degree`; otherwise
    those of degree at most `max_degree` in each variable.
    """
    exponents = itertools.product(range(max_degree + 1), repeat=n_dim)
    if total:
        exponents = (k for k in exponents if sum(k) <= max_degree)
    return np.array(list(exponents))


def assert_integrates_exactly(quadrature, exponents):
    # (n_points, n_monomials) values of each monomial at each unit sigma point.
    values = np.prod(np.asarray(quadrature.xi)[:, None, :] ** exponents[None], axis=-1)
    expected = [standard_normal_moment(k) for k in exponents]
    npt.assert_allclose(
        np.asarray(quadrature.wm) @ values, expected, rtol=1e-5, atol=1e-4
    )


@pytest.mark.parametrize("n_dim", DIMENSIONS)
@pytest.mark.parametrize("rule", RULES)
def test_degree_three_exactness(rule, n_dim):
    # Every rule here integrates all polynomials of total degree 3 exactly.
    weights, n_points = RULES[rule]
    quadrature = weights(n_dim)
    assert quadrature.xi.shape[0] == n_points(n_dim)
    assert_integrates_exactly(quadrature, monomial_exponents(n_dim, 3))


@pytest.mark.parametrize("n_dim", DIMENSIONS)
@pytest.mark.parametrize("rule", RULES)
def test_sigma_points_moments(rule, n_dim):
    weights, _ = RULES[rule]
    rng = np.random.default_rng(n_dim)
    m = rng.normal(size=n_dim).astype(np.float32)
    chol = random_chol(rng, n_dim)
    cov = chol @ chol.T
    sigma_points = weights(n_dim).get_sigma_points(m, chol)

    npt.assert_allclose(sigma_points.mean, m, atol=1e-5)
    npt.assert_allclose(sigma_points.covariance(sigma_points), cov, atol=1e-5)

    # Cross-covariance with the images under an affine map.
    A = rng.normal(size=(n_dim + 1, n_dim)).astype(np.float32)
    c = rng.normal(size=n_dim + 1).astype(np.float32)
    images = sigma_points._replace(points=sigma_points.points @ A.T + c)
    npt.assert_allclose(images.mean, A @ m + c, atol=1e-5)
    npt.assert_allclose(sigma_points.covariance(images), cov @ A.T, atol=1e-4)


@pytest.mark.parametrize("n_dim", DIMENSIONS)
@pytest.mark.parametrize("order", [1, 2, 4])
def test_gauss_hermite_order(order, n_dim):
    quadrature = gauss_hermite.weights(n_dim, order=order)
    assert quadrature.xi.shape == (order**n_dim, n_dim)

    # The tensor-product rule is exact up to degree 2 * order - 1 in each variable.
    assert_integrates_exactly(
        quadrature, monomial_exponents(n_dim, 2 * order - 1, total=False)
    )

    # x_1^(2 * order) is not integrated exactly.
    estimate = quadrature.wm @ quadrature.xi[:, 0] ** (2 * order)
    assert not np.isclose(estimate, standard_normal_moment([2 * order]), rtol=1e-2)
