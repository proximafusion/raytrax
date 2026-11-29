"""Shkarofsky integral functions F_{q+1/2}(s) for the warm plasma dielectric tensor."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from raytrax.math.faddeeva import plasma_dispersion_function as Z
from raytrax.types import ScalarFloat

# F_{1/2} and F_{3/2} are Z-function base cases — stable at any psi, only need
# a tiny threshold to avoid literal 0/0 in the (z_plus - z_minus)/(2*psi) formula.
_PSI_TOLERANCE_BASE = 1e-6

# Backward compatibility for callers that referenced the old recurrence threshold.
_PSI_TOLERANCE = _PSI_TOLERANCE_RECUR = 0.05


def _integrate_orders(psi, phi, q_max):
    """Integrate the higher orders on the Landau contour for real Doppler shift."""
    # With p = psi² at fixed phi, F_(nu+1) = (1 + d/dp) F_nu.
    # The Z-function expression for F_(3/2) is the Gaussian integral of
    # -d / sqrt(pi), where d = 1 / ((t + phi)² - p). Differentiation under
    # the integral gives P_0 = d, P_n = d (1 + n P_(n-1)).
    psi, phi = jnp.broadcast_arrays(psi, phi)
    psi = psi[..., None]
    upper = jnp.imag(phi) > 0
    lower_phi = jnp.where(upper, -phi, phi)[..., None]
    # Shift below the poles. The Gaussian is negligible beyond nine thermal
    # widths. Increase the resolution for the repeated poles at higher orders.
    shift = max(2.0, np.sqrt(q_max / 3))
    panels = int(np.ceil(9 * (40 + 4 * q_max) / (2 * np.pi * shift)))
    grid = np.linspace(-9.0, 9.0, 2 * panels + 1) - 1j * shift
    weights = jnp.asarray(-np.exp(-(grid**2)) * (9 / panels) / np.sqrt(np.pi))
    d = 1 / ((jnp.asarray(grid) + lower_phi) ** 2 - psi**2)

    # The residue on the real phi axis gives the absorptive part. Integrate
    # it separately to retain exponentially weak damping in the wings. The
    # same residue continues the result to the other sheet for Im(phi) > 0.
    pole = jnp.where(jnp.imag(phi) >= 0, phi, 0.0)[..., None]
    nodes, gauss_weights = np.polynomial.legendre.leggauss(max(32, q_max + 12))
    slope = 2 * psi * pole
    sign = jnp.where(jnp.real(slope) < 0, -1.0, 1.0)
    # Measure distance from the endpoint with the largest integrand. Truncate
    # only the exponentially small tail when the angular peak is narrow.
    width = jnp.minimum(2.0, (3 * q_max + 48) / jnp.maximum(abs(jnp.real(slope)), 1.0))
    x = width * jnp.asarray((nodes + 1) / 2)
    angular = (
        -np.sqrt(np.pi)
        * pole
        * width
        * jnp.asarray(gauss_weights / 2)
        * jnp.exp(-((pole - sign * psi) ** 2) - sign * slope * x)
    )
    angular_factor = pole**2 * x * (2 - x)
    polynomial = d
    result = []
    for n in range(1, q_max):
        polynomial = d * (1 + n * polynomial)
        angular = angular * angular_factor / n
        value = jnp.sum(weights * polynomial, axis=-1)
        residue = jnp.sum(angular, axis=-1)
        value = jnp.where(jnp.real(phi) == 0, value.real, value)
        value = jnp.where(jnp.imag(phi) == 0, value.real + 1j * residue.real, value)
        result.append(jnp.where(upper, value + 2j * residue, value))
    return result


@functools.partial(jax.jit, static_argnames=["q_max"])
def _shkarofsky_sequence(
    psi: ScalarFloat,
    phi: ScalarFloat,
    q_max: int,
) -> list:
    """Compute F_{q+1/2} for q=0..q_max for real Doppler shift."""
    if q_max < 0:
        return []

    is_psi_zero_base = jnp.abs(psi) < _PSI_TOLERANCE_BASE

    # F_{1/2} and F_{3/2}, eqs. 29-30 of Krivensky and Orefice (psi != 0).
    # One vectorized Z call for all arguments: each w(z) is a serial 40-term
    # Horner chain, so separate scalar calls are latency bound (~7x slower).
    z_plus, z_minus, z_mid = Z(
        jnp.stack(jnp.broadcast_arrays(psi - phi, -psi - phi, -phi))
    )
    f0_nonzero = -(z_plus + z_minus) / (2 * phi)
    # Use a safe denominator to avoid 0/0: jnp.where evaluates both branches,
    # so replace psi with 1 when at the base threshold to suppress NaN/Inf.
    safe_psi = jnp.where(is_psi_zero_base, jnp.ones_like(psi), psi)
    f1_nonzero = -(z_plus - z_minus) / (2 * safe_psi)

    # F_{1/2}, eq. 31. For F_{3/2} in the psi -> 0 limit we use -Z'(-phi);
    # the original paper appears to have a sign typo for this term.
    f0_zero = -z_mid / phi
    f1_zero = 2 * (1 - phi * z_mid)  # -Z'(-phi), with Z' = -2(1 + zZ)
    f0 = jnp.where(is_psi_zero_base, f0_zero, f0_nonzero)
    f1 = jnp.where(is_psi_zero_base, f1_zero, f1_nonzero)

    if q_max == 0:
        return [f0]
    if q_max == 1:
        return [f0, f1]

    def upward():
        # Eq. 26 is well conditioned when psi² dominates both coefficients.
        values = [f0, f1]
        for q in range(2, q_max + 1):
            values.append((1 + phi**2 * values[-2] - (q - 1.5) * values[-1]) / psi**2)
        return values[2:]

    well_conditioned = (jnp.abs(psi) ** 2 >= jnp.maximum(q_max, jnp.abs(phi) ** 2)) & (
        phi != 0
    )
    higher = jax.lax.cond(
        jnp.all(well_conditioned), upward, lambda: _integrate_orders(psi, phi, q_max)
    )
    return [f0, f1, *higher]


def shkarofsky(
    z: ScalarFloat | jax.Array,
    mu: ScalarFloat,
    n_par: ScalarFloat,
    w: ScalarFloat,
    w_c: ScalarFloat,
    q_max: int,
) -> list:
    r"""Compute Shkarofsky functions :math:`\mathcal{F}_{q+1/2}(s)` for q = 0, 1, ..., q_max.

    Computes the two Z-function base cases and uses upward recurrence where
    it is well conditioned. Elsewhere the higher orders are integrated on a
    shifted Gaussian contour. Harmonic indices may be evaluated together.

    The function is defined as

    .. math::

        \mathcal{F}_{q+\tfrac{1}{2}}(s) = \left( \frac{\mu}{2\pi} \right)^{1/2}
        \int_{-\infty}^{+\infty} d\rho \, \exp\left( -\tfrac{1}{2} \mu \rho^2 \right)
        F_q(\mu \beta_s),

    (see section 3 of Krivensky and Orefice, J. Plasma Physics (1983), vol. 30, part 1,
    pp. 125-131).

    Args:
        z: Harmonic index (integer, can be negative), or an array of them.
        mu: Inverse normalized temperature, mu = 2 / v_th^2.
        n_par: Parallel refractive index.
        w: Angular wave frequency (2*pi*f).
        w_c: Angular cyclotron frequency.
        q_max: Maximum q value (returns q = 0, 1, ..., q_max).

    Returns:
        List of length q_max + 1, where element i is F_{i+1/2}(z), shaped like z.
    """
    psi = jnp.asarray(n_par * jnp.sqrt(mu / 2), jnp.complex128)
    alpha_s = jnp.asarray(n_par**2 / 2 - (1 - z * w_c / w), jnp.complex128)
    # When alpha_s < 0: sqrt(mu*alpha_s) = +i*|phi|, but the correct branch is -i*|phi|.
    # Using the complex conjugate of the raw sqrt gives the right sign in both cases:
    #   alpha_s > 0 => sqrt real => conj = sqrt  (unchanged)
    #   alpha_s < 0 => sqrt = +i*|phi| => conj = -i*|phi|  (correct branch)
    phi = jnp.conj(jnp.sqrt(jnp.asarray(mu * alpha_s, jnp.complex128)))

    return _shkarofsky_sequence(psi, phi, q_max)
