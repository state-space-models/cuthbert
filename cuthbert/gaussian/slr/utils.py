"""Utility functions (quadrature validation) for the SLR Kalman filter and smoother."""

from cuthbertlib.quadrature import Quadrature
from cuthbertlib.quadrature.unscented import UnscentedQuadrature


def check_quadrature(quadrature: Quadrature) -> None:
    """Raise if `quadrature` is not supported by the SLR Kalman filter and smoother.

    Args:
        quadrature: Quadrature rule to check.

    Raises:
        ValueError: If `quadrature` is an unscented rule. The square root
            linearization weights the conditional noise by the unscented covariance
            weights, which do not sum to one, so the filter and smoother would
            silently return wrong results. See
            https://github.com/state-space-models/cuthbert/issues/289.
    """
    if isinstance(quadrature, UnscentedQuadrature):
        raise ValueError(
            "Unscented quadrature rules are not yet supported by the SLR Kalman "
            "filter and smoother, see "
            "https://github.com/state-space-models/cuthbert/issues/289. "
            "Use a cubature or Gauss-Hermite rule instead."
        )
