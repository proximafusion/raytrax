"""Shkarofsky integral functions F_{q+1/2}(s) for the warm plasma dielectric tensor."""

import functools

import jax
import jax.numpy as jnp

from raytrax.math.faddeeva import plasma_dispersion_function as Z
from raytrax.types import ScalarFloat

# F_{1/2} and F_{3/2} are Z-function base cases — stable at any psi, only need
# a tiny threshold to avoid literal 0/0 in the (z_plus - z_minus)/(2*psi) formula.
_PSI_TOLERANCE_BASE = 1e-6

# Upward recurrence (q≥2): F_q = (1 + phi²·F_{q-2} - (q-1.5)·F_{q-1}) / psi²
# multiplies an error by up to (q-1.5)/psi² per step. Below this psi the higher
# orders come from their expansion in psi² about psi = 0 instead.
_PSI_TOLERANCE_RECUR = 1.0

# Keep the old name as an alias so external references don't break.
_PSI_TOLERANCE = _PSI_TOLERANCE_RECUR

# Terms of the expansion in psi². Below psi = 1 the first term left out is below 1e-16
# of the sum.
_SERIES_TERMS = 18

# The upward recurrences, of eq. 26 and at psi = 0, multiply an error by up to
# |phi²|/(q - 1/2) or |phi/psi| per step. Where |phi²| is at least
# max(40, 2·(q_max + 10)) and 36·psi², the real parts of the higher orders recur
# downward instead, from an estimate 10 orders above q_max, which divides an error by
# at least that much per step.
_DOWNWARD_EXTRA_ORDERS = 10
_DOWNWARD_MIN_PHI_SQUARED = 40.0
_DOWNWARD_MIN_PHI_OVER_PSI_SQUARED = 36.0


def _series_orders(p, phi2, f0_zero, f1_zero, q_max: int) -> list:
    """F_{q+1/2} for q = 2..q_max from the expansion in p = psi² about psi = 0.

    Expanding exp(-p·t/(1+t)) in F_{q+1/2} = ∫ exp(phi²·t - p·t/(1+t)) (1+t)^-(q+1/2) dt
    over t > 0, the integral for phi on the negative imaginary axis, gives
    F_{q+1/2}(p) = exp(-p)·sum_k p^k/k!·F_{q+k+1/2}(0). The psi = 0 orders recur
    upward, F_{m+1/2}(0) = (1 + phi²·F_{m-1/2}(0)) / (m - 1/2). With phi² real the
    imaginary parts, the exponentially small damping in the wings, keep their
    relative accuracy there.
    """
    zero = [f0_zero, f1_zero]
    for m in range(2, q_max + _SERIES_TERMS + 1):
        zero.append((1 + phi2 * zero[-1]) * (1 / (m - 0.5)))
    weight = jnp.exp(-p)
    orders = [weight * zero[q] for q in range(2, q_max + 1)]
    for k in range(1, _SERIES_TERMS + 1):
        weight = weight * p / k
        orders = [
            order + weight * zero[q + k]
            for order, q in zip(orders, range(2, q_max + 1), strict=True)
        ]
    return orders


def _downward_orders(p, phi2, q_max: int) -> list:
    """F_{q+1/2} for q = 2..q_max from the recurrence of eq. 26 downward,
    F_{q-3/2} = (psi²·F_{q+1/2} + (q-1.5)·F_{q-1/2} - 1) / phi².

    It starts from F_{n+1/2} ≈ 1/s + (n + 2·psi² + 1/2)/s³ with
    s = n + psi² + 1/2 - phi², the leading terms of the expansion for large |phi²|,
    10 orders above q_max.
    """

    def estimate(n):
        s = n + p + 0.5 - phi2
        return 1 / s + (n + 2 * p + 0.5) / s**3

    start = q_max + _DOWNWARD_EXTRA_ORDERS
    later, current = estimate(start + 1), estimate(start)
    inverse = 1 / phi2
    orders = {}
    for n in range(start + 1, 3, -1):
        later, current = current, (p * later + (n - 1.5) * current - 1) * inverse
        orders[n - 2] = current
    return [orders[q] for q in range(2, q_max + 1)]


@functools.partial(jax.jit, static_argnames=["q_max"])
def _shkarofsky_sequence(
    psi: ScalarFloat,
    phi: ScalarFloat,
    q_max: int,
) -> list:
    """Compute F_{q+1/2} for q=0..q_max, see _sequence_values."""
    return list(_sequence(psi, phi, q_max))


@functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
def _sequence(psi, phi, q_max: int) -> tuple:
    # One order more than needed, also without differentiation, so that the
    # values agree with those of _sequence_jvp: the downward recurrence starts
    # q_max + _DOWNWARD_EXTRA_ORDERS above the lowest order.
    return tuple(_sequence_values(psi, phi, q_max + 1, keep=q_max + 1))


@_sequence.defjvp
def _sequence_jvp(q_max: int, primals, tangents):
    """Derivatives from the orders themselves, so that differentiation does not run
    through the series and recurrences of _sequence_values.

    By the Laplace integral, dF_{q+1/2}/dpsi = 2 psi (F_{q+3/2} - F_{q+1/2}) and
    dF_{q+1/2}/dphi = 2 phi (F_{q-1/2} - F_{q+1/2}).
    """
    psi, phi = primals
    psi_dot, phi_dot = tangents
    orders = _sequence_values(psi, phi, q_max + 1)
    p_dot = 2 * psi * psi_dot
    phi2_dot = 2 * phi * phi_dot
    # F_{-1/2} from eq. 26 at q = 1: psi² F_{3/2} = 1 + phi² F_{-1/2} + F_{1/2} / 2.
    # At phi = 0 F_{1/2} itself diverges; the safe denominator only avoids 0/0.
    safe_phi = jnp.where(phi == 0, 1.0, phi)
    lower = (psi**2 * orders[1] - 1 - 0.5 * orders[0]) / safe_phi**2
    values, values_dot = [], []
    for q in range(q_max + 1):
        values.append(orders[q])
        values_dot.append(
            (orders[q + 1] - orders[q]) * p_dot + (lower - orders[q]) * phi2_dot
        )
        lower = orders[q]
    return tuple(values), tuple(values_dot)


def _sequence_values(
    psi: ScalarFloat,
    phi: ScalarFloat,
    q_max: int,
    keep: int | None = None,
) -> list:
    """Compute F_{q+1/2} for q=0..q_max, and return the first `keep` of them.

    psi is real and phi real or on the negative imaginary axis, as shkarofsky()
    gives them. The orders above F_{3/2} recur upward from the two base cases where
    psi ≥ 1, come from their expansion in psi² where psi < 1, and take their real
    parts from the downward recurrence where |phi²| is large, see
    _DOWNWARD_MIN_PHI_SQUARED.
    """
    if q_max < 0:
        return []

    # Base cases use a tight threshold: the nonzero formulas are well-conditioned
    # for all psi down to ~1e-6; only at literal psi=0 do we get 0/0 in f1_nonzero.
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
        return [f0][:keep]
    if q_max == 1:
        return [f0, f1][:keep]

    # psi² and phi² are real, so the recurrences below scale complex values by real
    # factors.
    p = jnp.real(psi) ** 2
    phi2 = jnp.real(phi) ** 2 - jnp.imag(phi) ** 2
    is_psi_small = jnp.abs(psi) < _PSI_TOLERANCE_RECUR

    # Upward recurrence, eq. 26, psi != 0 branch, with a safe denominator below
    # the threshold, where its values are not used. For q = 2, cancel phi in
    # phi² * F_{1/2} = -(phi / 2) * (Z(psi - phi) + Z(-psi - phi)) so phi = 0
    # does not produce 0 * inf = NaN.
    inverse_p = 1 / jnp.where(is_psi_small, 1.0, p)
    upward = [f0, f1, (1 - 0.5 * phi * (z_plus + z_minus) - 0.5 * f1) * inverse_p]
    for q in range(3, q_max + 1):
        upward.append((1 + phi2 * upward[-2] - (q - 1.5) * upward[-1]) * inverse_p)
    series = _series_orders(p, phi2, f0_zero, f1_zero, q_max)
    nearer = [
        jnp.where(is_psi_small, s, u) for s, u in zip(series, upward[2:], strict=True)
    ]

    # The imaginary parts stay those of the expansion or of the upward recurrence:
    # zero for imaginary phi, exact for psi < 1, and exponentially small for real phi
    # at |phi| ≥ 6·psi ≥ 6.
    x = jnp.abs(phi2)
    is_phi_large = (
        (x >= max(_DOWNWARD_MIN_PHI_SQUARED, 2 * (q_max + _DOWNWARD_EXTRA_ORDERS)))
        & (x >= _DOWNWARD_MIN_PHI_OVER_PSI_SQUARED * p)
        & (jnp.imag(phi) <= 0)
    )
    safe_phi2 = jnp.where(is_phi_large, phi2, -1.0)
    downward = _downward_orders(p, safe_phi2, q_max)
    higher = (
        jnp.where(is_phi_large, d + 1j * jnp.imag(n), n)
        for d, n in zip(downward, nearer, strict=True)
    )
    # Without the barrier XLA fuses the orders into each of their uses in the
    # dielectric tensor and computes them again there. The orders pass it as one
    # array: as separate arrays, or with an order that is not used, they make
    # jax.vmap about twice as slow.
    orders = jnp.stack(jnp.broadcast_arrays(f0, f1, *higher))[:keep]
    return list(jax.lax.optimization_barrier(orders))


def _phi_from_phi2(phi2: jax.Array) -> jax.Array:
    """Map real phi² = mu * alpha_s to phi on the physical branch (+sqrt or -i*sqrt)."""
    return jnp.where(
        phi2 >= 0.0,
        jnp.sqrt(jnp.maximum(phi2, 0.0)) + 0j,
        -1j * jnp.sqrt(jnp.maximum(-phi2, 0.0)),
    )


@functools.partial(jax.jit, static_argnames=["q_max"])
def _shkarofsky_sequence_phi2(
    psi: jax.Array,
    phi2: jax.Array,
    q_max: int,
) -> list:
    """Compute F_{q+1/2} for q=0..q_max from real (psi, phi²), differentiating in phi²."""
    return list(_sequence_phi2(psi, phi2, q_max))


@functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
def _sequence_phi2(psi, phi2, q_max: int) -> tuple:
    phi = _phi_from_phi2(phi2)
    return tuple(_sequence_values(psi, phi, q_max + 1, keep=q_max + 1))


@_sequence_phi2.defjvp
def _sequence_phi2_jvp(q_max: int, primals, tangents):
    """Derivatives in (psi, phi²), avoiding sqrt'(0) = inf at alpha_s = 0."""
    psi, phi2 = primals
    psi_dot, phi2_dot = tangents
    orders = _sequence_values(psi, _phi_from_phi2(phi2), q_max + 1)
    p_dot = 2 * psi * psi_dot
    safe_phi2 = jnp.where(phi2 == 0, 1.0, phi2)
    lower = (psi**2 * orders[1] - 1 - 0.5 * orders[0]) / safe_phi2
    values, values_dot = [], []
    for q in range(q_max + 1):
        values.append(orders[q])
        values_dot.append(
            (orders[q + 1] - orders[q]) * p_dot + (lower - orders[q]) * phi2_dot
        )
        lower = orders[q]
    return tuple(values), tuple(values_dot)


@functools.partial(jax.custom_jvp, nondiff_argnums=(3,))
def _sequence_dielectric(
    psi, phi2_0, phi2_s, q_max: int
) -> tuple[jax.Array, jax.Array]:
    """Compute F_{3/2}(s=0) and F_{q>=2} for [s=0, *s!=0] in one vectorized call."""
    phi2 = jnp.concatenate([jnp.atleast_1d(phi2_0), phi2_s])
    orders = _sequence_values(psi, _phi_from_phi2(phi2), q_max + 1, keep=q_max + 1)
    return orders[1][0], jnp.stack(orders[2:], axis=1)


@_sequence_dielectric.defjvp
def _sequence_dielectric_jvp(q_max: int, primals, tangents):
    """JVP excluding F_{1/2} of s != 0 harmonics so alpha_s = 0 cannot poison VJP."""
    psi, phi2_0, phi2_s = primals
    psi_dot, phi2_0_dot, phi2_s_dot = tangents
    phi2 = jnp.concatenate([jnp.atleast_1d(phi2_0), phi2_s])
    phi2_dot = jnp.concatenate([jnp.atleast_1d(phi2_0_dot), phi2_s_dot])
    orders = _sequence_values(psi, _phi_from_phi2(phi2), q_max + 1)
    p_dot = 2 * psi * psi_dot
    f1_0 = orders[1][0]
    f1_0_dot = (orders[2][0] - orders[1][0]) * p_dot + (
        orders[0][0] - orders[1][0]
    ) * phi2_0_dot
    f_higher = jnp.stack(orders[2 : q_max + 1], axis=1)
    f_higher_dot = jnp.stack(
        [
            (orders[q + 1] - orders[q]) * p_dot + (orders[q - 1] - orders[q]) * phi2_dot
            for q in range(2, q_max + 1)
        ],
        axis=1,
    )
    return (f1_0, f_higher), (f1_0_dot, f_higher_dot)


@functools.partial(jax.jit, static_argnames=["q_max"])
def _shkarofsky_dielectric(
    z_nonzero: jax.Array,
    mu: ScalarFloat,
    n_par: ScalarFloat,
    w: ScalarFloat,
    w_c: ScalarFloat,
    q_max: int,
) -> tuple[jax.Array, jax.Array]:
    """Compute F_{3/2}(s=0) and F_{2+1/2..q_max+1/2} for [0, *z_nonzero] in one call."""
    psi = jnp.asarray(n_par * jnp.sqrt(mu / 2), jnp.float64)
    phi2_0 = jnp.asarray(mu * (n_par**2 / 2 - 1.0), jnp.float64)
    phi2_s = jnp.asarray(mu * (n_par**2 / 2 - (1.0 - z_nonzero * w_c / w)), jnp.float64)
    return _sequence_dielectric(psi, phi2_0, phi2_s, q_max)


def shkarofsky(
    z: ScalarFloat | jax.Array,
    mu: ScalarFloat,
    n_par: ScalarFloat,
    w: ScalarFloat,
    w_c: ScalarFloat,
    q_max: int,
) -> list:
    r"""Compute Shkarofsky functions :math:`\mathcal{F}_{q+1/2}(s)` for q = 0, 1, ..., q_max.

    Computes the two base cases (q=0, q=1) from 3 plasma dispersion function
    evaluations per harmonic index, regardless of q_max. The higher orders come
    from the upward recurrence for psi ≥ 1, from their expansion in psi² for
    psi < 1 and, for large |phi²|, from the downward recurrence. Passing all
    harmonic indices as one array evaluates them in a single vectorized call.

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
    psi = jnp.asarray(n_par * jnp.sqrt(mu / 2), jnp.float64)
    phi2 = jnp.asarray(mu * (n_par**2 / 2 - (1 - z * w_c / w)), jnp.float64)

    return _shkarofsky_sequence_phi2(psi, phi2, q_max)
