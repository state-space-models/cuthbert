# Quadrature based linearization

This sub-repository is concerned with the problem of forming linear $Y \approx
A X + b + \epsilon$ (where $\epsilon$ is a zero-mean Gaussian with covariance
$Q$) approximations to general statistical models $p(y \mid x)$ which either
exhibit additive noise:

$$
p(y \mid x) = N(y; f(x), \Sigma)
$$

where $f$ is a deterministic function and $\Sigma$ a given covariance matrix,
or for which the conditional mean and covariance

$$
\mathbb{E}[Y \mid X=x] = m(x), \quad \mathbb{V}[Y \mid X=x] = c(x)
$$

are known or can be approximated otherwise.
This approximation is done by minimizing (approximately for the latter, exactly
for the former) the expected [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)

$$
A, b, Q = \textrm{arg min } \mathbb{E}_{N(X \mid m, P)}\left[\textrm{KL}(p(y \mid X) \| N(y; AX + b, Q))\right].
$$

All covariances are handled in square-root form: $P$, $\Sigma$ and the
conditional covariance $c(x)$ are given as generalised Cholesky factors (a
lower-triangular matrix $C$ with $C C^\top$ equal to the covariance), and $Q$ is
returned as a generalised Cholesky factor $L$ with $Q = L L^\top$. This is more
numerically stable and allows singular noise covariances.

A typical call to the library would then be:

```python
mean_and_chol_cov_fn = lambda x: (jnp.sin(x), jnp.sqrt(1e-3) * jnp.eye(2))
quadrature_method = quadrature.gauss_hermite.weights(n_dim=2, order=3)
m = jnp.zeros((2,))
chol_cov = jnp.eye(2)
A, b, L = quadrature.conditional_moments(mean_and_chol_cov_fn, m, chol_cov, quadrature_method)
```
