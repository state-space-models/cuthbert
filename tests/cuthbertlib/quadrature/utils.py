from functools import partial

import numpy as np

from cuthbertlib.quadrature import cubature, gauss_hermite, unscented

# (rule, number of sigma points as a function of the dimension)
RULES = {
    "cubature": (cubature.weights, lambda n: 2 * n),
    "unscented": (unscented.weights, lambda n: 2 * n + 1),
    "unscented_alpha1": (
        partial(unscented.weights, alpha=1.0, beta=0.0),
        lambda n: 2 * n + 1,
    ),
    "gauss_hermite": (gauss_hermite.weights, lambda n: 3**n),
}


def random_chol(rng, dim):
    """A random lower-triangular factor with diagonal bounded away from zero."""
    chol = np.tril(rng.normal(size=(dim, dim)))
    chol[np.diag_indices(dim)] = np.abs(chol.diagonal()) + 0.5
    return chol.astype(np.float32)
