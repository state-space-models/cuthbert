# Quadrature

This sub-repository provides Gaussian quadrature rules, and uses them to form
linear-Gaussian approximations $Y \approx A X + b + \epsilon$, with $\epsilon$ a
zero-mean Gaussian with covariance $Q$, of a conditional distribution $p(y \mid x)$
under $X \sim N(m, P)$.

The rules are built by `cubature.weights`, `gauss_hermite.weights` and
`unscented.weights`. Each returns a `Quadrature`, whose `get_sigma_points` gives
the weighted `SigmaPoints` of a Gaussian distribution.

The conditional distribution is given either with additive noise,

$$
p(y \mid x) = N(y; f(x), \Sigma),
$$

where $f$ is a deterministic function and $\Sigma$ a given covariance matrix
(`functional`), or by its conditional mean and covariance (`conditional_moments`),

$$
\mathbb{E}[Y \mid X=x] = m(x), \quad \mathbb{V}[Y \mid X=x] = C(x) C(x)^\top.
$$

The linearization is the statistical linear regression, which minimizes the expected
[Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)

$$
A, b, Q = \textrm{arg min } \mathbb{E}_{N(X \mid m, P)}\left[\textrm{KL}(p(y \mid X) \| N(y; AX + b, Q))\right],
$$

with the expectations over $X$ approximated by the quadrature rule.

All covariances are handled in square-root form: $P$, $\Sigma$ and the
conditional covariance are given as generalised Cholesky factors (a
lower-triangular matrix such as $C(x)$ above, whose outer product is the
covariance), and $Q$ is returned as a generalised Cholesky factor $L$ with
$Q = L L^\top$. This is more numerically stable and allows singular noise
covariances.

A typical call is:

```python
mean_and_chol_cov_fn = lambda x: (jnp.sin(x), jnp.sqrt(1e-3) * jnp.eye(2))
quadrature_method = quadrature.gauss_hermite.weights(n_dim=2, order=3)
m = jnp.zeros((2,))
chol_cov = jnp.eye(2)
A, b, L = quadrature.conditional_moments(mean_and_chol_cov_fn, m, chol_cov, quadrature_method)
```
