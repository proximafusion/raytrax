"""Modified Bessel functions (K₂, exponentially scaled Kν) used in the relativistic Maxwell-Jüttner distribution."""

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

# Minimum argument where the Chebyshev-fitted Hankel modulus/phase polynomials
# for J_0 and J_1 are valid. On z >= 8 (y = (8/z)^2 in [0, 1]), degree-9
# polynomials for P_0, Q_0, P_1, Q_1 reach ~1.3e-15 absolute error, and upward
# recurrence to order n is stable for z >= max(8, n). Below that threshold the
# ascending power series has <= 1.7e-14 error (and < 1e-15 for z <= 2).
_JV_ASYMP_MIN_Z = 8.0

# Degree-9 Chebyshev interpolants of the Hankel amplitude/phase factors
#   P_v(y) = sqrt(pi*z/2) * ( J_v(z) cos(chi_v) + Y_v(z) sin(chi_v))
#   Q_v(y) = z * sqrt(pi*z/2) * (-J_v(z) sin(chi_v) + Y_v(z) cos(chi_v))
# with chi_v = z - (v/2 + 1/4)*pi, in descending powers of y = (8/z)^2 on [0, 1].
_JV_ASYMP_P0 = np.array(
    [
        -6.50463668697237744e-10,
        4.35216736556326370e-09,
        -1.47141475470026202e-08,
        3.77361699649197888e-08,
        -1.00092270578739980e-07,
        3.61479802183765017e-07,
        -2.18384047833527707e-06,
        2.73808778797089452e-05,
        -1.09863281232839400e-03,
        9.99999999999999223e-01,
    ]
)
_JV_ASYMP_Q0 = np.array(
    [
        4.13269724562221440e-09,
        -2.72069106245019844e-08,
        8.90096100871540678e-08,
        -2.12740162396944987e-07,
        4.93512049554964868e-07,
        -1.44827320036293451e-06,
        6.59007126801265994e-06,
        -5.54462575502782208e-05,
        1.14440918272674290e-03,
        -1.25000000000287770e-01,
    ]
)
_JV_ASYMP_P1 = np.array(
    [
        7.25316244075020434e-10,
        -4.79291667773351491e-09,
        1.60841707609775910e-08,
        -4.12794554616112160e-08,
        1.10770461661223231e-07,
        -4.09723366976062773e-07,
        2.58091167620268242e-06,
        -3.52039870705073019e-05,
        1.83105468732476496e-03,
        1.00000000000000022e00,
    ]
)
_JV_ASYMP_Q1 = np.array(
    [
        -7.54968744176706498e-09,
        4.45549413103223542e-08,
        -1.27858037524609069e-07,
        2.67356472835076277e-07,
        -5.66494687312093625e-07,
        1.62967882509415872e-06,
        -7.60672966811045987e-06,
        6.77680423058038447e-05,
        -1.60217288075486012e-03,
        3.75000000000795419e-01,
    ]
)


def _jv_switch_z(order: int) -> float:
    """Switchover z between ascending power series and asymptotic expansion."""
    return max(_JV_ASYMP_MIN_Z, float(order))


def _jv_series_poly(order: int, q, z_switch: float):
    """Ascending power series for S_order(q) = J_order(z) / (z/2)^order with q = z^2/4."""
    nterms = max(24, math.ceil(2.0 * z_switch + 8))
    coefficients = [
        (-1) ** k / (math.factorial(k) * math.factorial(k + order))
        for k in range(nterms)
    ]
    return jnp.polyval(jnp.asarray(coefficients[::-1]), q)


def _jv_asymp(order: int, z):
    """J_order(z) for z >= max(8, order) via Chebyshev-fitted Hankel factors and upward recurrence."""
    inv_z = 1.0 / z
    y = (_JV_ASYMP_MIN_Z * inv_z) ** 2
    scale = jnp.sqrt(2.0 / (jnp.pi * z))
    chi0 = z - 0.25 * jnp.pi
    c0 = jnp.cos(chi0)
    s0 = jnp.sin(chi0)
    j0 = scale * (
        jnp.polyval(jnp.asarray(_JV_ASYMP_P0), y) * c0
        - inv_z * jnp.polyval(jnp.asarray(_JV_ASYMP_Q0), y) * s0
    )
    if order == 0:
        return j0
    j1 = scale * (
        jnp.polyval(jnp.asarray(_JV_ASYMP_P1), y) * s0
        + inv_z * jnp.polyval(jnp.asarray(_JV_ASYMP_Q1), y) * c0
    )
    if order == 1:
        return j1
    # Upward recurrence is stable for z >= order.
    j_prev, j_curr = j0, j1
    for k in range(1, order):
        j_next = (2.0 * k * inv_z) * j_curr - j_prev
        j_prev, j_curr = j_curr, j_next
    return j_curr


def _jv_nonneg(order: int, z):
    """Bessel J_order(z) for non-negative integer order and z >= 0."""
    z_switch = _jv_switch_z(order)
    use_series = z <= z_switch
    half_z = jnp.where(use_series, z, 0.0) / 2.0
    small = half_z**order * _jv_series_poly(order, half_z * half_z, z_switch)
    large = _jv_asymp(order, jnp.where(use_series, z_switch, z))
    return jnp.where(use_series, small, large)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def jv_series_q(order: int, q):
    """S with J_order(z) = (z/2)^order S(z^2/4), an entire function of q = z^2/4.

    Uses the ascending power series for |z| <= max(8, order), keeping q = 0
    smooth and singularity-free, and switches to a degree-9 Chebyshev Hankel
    approximation with upward recurrence at larger q so the polynomial does not
    blow up at large Larmor arguments.
    """
    q = jnp.asarray(q)
    z_switch = _jv_switch_z(order)
    q_switch = (z_switch / 2.0) ** 2
    use_series = q <= q_switch
    safe_q_small = jnp.where(use_series, q, 0.0)
    safe_q_large = jnp.where(use_series, q_switch, q)
    half_z = jnp.sqrt(safe_q_large)
    inv_half_z = 1.0 / half_z
    large = _jv_asymp(order, 2.0 * half_z) * (inv_half_z**order)
    return jnp.where(use_series, _jv_series_poly(order, safe_q_small, z_switch), large)


@jv_series_q.defjvp
def _jv_series_q_jvp(order, primals, tangents):
    """Custom JVP rule: d/dq S_order(q) = -S_{order+1}(q)."""
    (q,) = primals
    (dq,) = tangents
    return jv_series_q(order, q), -jv_series_q(order + 1, q) * dq


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def jv_jax(v, z):
    """Compute the Bessel function of the first kind of integer order.

    Pure JAX implementation compatible with ``jax.vmap``, ``jax.jit``, and
    automatic differentiation across all real arguments.

    Args:
        v: integer order of the Bessel function
        z: real argument
    """
    # For negative integer order: J_{-n}(z) = (-1)^n J_n(z)
    abs_v = abs(v)
    # For negative z: J_n(-z) = (-1)^n J_n(z) for integer n
    abs_z = jnp.abs(z)
    result = _jv_nonneg(abs_v, abs_z)
    # Apply sign for negative z: (-1)^abs_v
    result = jnp.where(z < 0, (-1.0) ** abs_v * result, result)
    # Apply sign for negative order: (-1)^abs_v
    return jnp.where(v < 0, (-1.0) ** abs_v * result, result)


@jv_jax.defjvp
def jv_jax_jvp(v, primals, tangents):
    """Custom JVP rule: dJ_v/dz = 0.5 * (J_{v-1}(z) - J_{v+1}(z))."""
    (z,) = primals
    (dz,) = tangents
    jv = jv_jax(v, z)
    djv_dz = 0.5 * (jv_jax(v - 1, z) - jv_jax(v + 1, z))
    return jv, djv_dz * dz


djv_jax = jax.grad(jv_jax, argnums=1)


# --- K_v power series for small z (DLMF 10.31.1) ---

_EULER_MASCHERONI = 0.5772156649015328606065120900824024

# Number of terms for the K_v power series (small z).
_KV_SERIES_NTERMS = 50

# Switch from series to asymptotic expansion at this z.
_KV_SWITCHOVER = 10.0


# Precomputed series coefficients
_K_FACTORIAL = np.array([math.factorial(k) for k in range(_KV_SERIES_NTERMS)], float)
_K_HARMONIC = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, _KV_SERIES_NTERMS))])
_I0_COEFFICIENTS = 1.0 / _K_FACTORIAL**2
_I1_COEFFICIENTS = 1.0 / (
    _K_FACTORIAL * _K_FACTORIAL * np.arange(1, _KV_SERIES_NTERMS + 1)
)
# psi(k+1) + psi(k+2) = -2*gamma + 2*H_k + 1/(k+1)
_K1_PSI_SUM = (
    -2 * _EULER_MASCHERONI + 2 * _K_HARMONIC + 1.0 / np.arange(1, _KV_SERIES_NTERMS + 1)
)


def _k0_series(z):
    """K_0(z) via power series (DLMF 10.31.1 with n=0).

    K_0(z) = -(ln(z/2) + gamma) I_0(z) + sum_{k=1}^N H_k (z/2)^{2k} / (k!)^2

    where H_k = 1 + 1/2 + ... + 1/k are harmonic numbers.
    """
    half_z = z / 2.0
    log_half_z = jnp.log(jnp.maximum(jnp.abs(half_z), 1e-300))
    q = half_z * half_z
    I0 = jnp.polyval(jnp.asarray(_I0_COEFFICIENTS[::-1]), q)
    harm_sum = jnp.polyval(jnp.asarray((_K_HARMONIC * _I0_COEFFICIENTS)[::-1]), q)
    return -(log_half_z + _EULER_MASCHERONI) * I0 + harm_sum


def _k1_series(z):
    """K_1(z) via power series (DLMF 10.31.1 with n=1).

    K_1(z) = 1/z + ln(z/2) I_1(z)
             - (z/4) sum_{k=0}^N [psi(k+1)+psi(k+2)] (z^2/4)^k / (k!(k+1)!)
    """
    half_z = z / 2.0
    log_half_z = jnp.log(jnp.maximum(jnp.abs(half_z), 1e-300))
    q = half_z * half_z
    # I_1(z) = sum_k (z/2)^{2k+1} / (k! (k+1)!)
    I1 = half_z * jnp.polyval(jnp.asarray(_I1_COEFFICIENTS[::-1]), q)
    series = jnp.polyval(jnp.asarray((_K1_PSI_SUM * _I1_COEFFICIENTS)[::-1]), q)
    return 1.0 / z + log_half_z * I1 - (z / 4.0) * series


def _kv_series(v, z):
    """K_v(z) for small z using K_0/K_1 series + upward recurrence.

    Uses the power series for K_0 and K_1 (DLMF 10.31.1) and the recurrence
    K_{n+1}(z) = K_{n-1}(z) + (2n/z) K_n(z) for higher integer orders.
    v must be a Python integer (passed via nondiff_argnums).
    """
    abs_v = abs(v)  # K_{-v} = K_v
    k0 = _k0_series(z)
    k1 = _k1_series(z)

    if abs_v == 0:
        return k0
    if abs_v == 1:
        return k1

    # Upward recurrence: K_{n+1} = K_{n-1} + (2n/z) K_n
    k_prev, k_curr = k0, k1
    for n in range(1, abs_v):
        k_next = k_prev + (2.0 * n / z) * k_curr
        k_prev, k_curr = k_curr, k_next
    return k_curr


# --- Asymptotic expansion for K_v(z) * exp(z) (large z) ---

# Number of terms in the asymptotic expansion for K_v(z) * exp(z).
_KVE_ASYMP_NTERMS = 20


def _kve_asymptotic(v, z):
    """Asymptotic expansion for kve(v, z) = K_v(z) * exp(z).

    kve(v, z) ~ sqrt(pi / (2z)) * sum_{k=0}^{N} a_k(v) / z^k

    where a_k(v) = prod_{j=1}^{k} (4v^2 - (2j-1)^2) / (8^k * k!)

    Accurate for large z (our application has z = mu = 2/v_th^2 > 50).
    v must be a Python integer (passed via nondiff_argnums).
    """
    # a_0 = 1, a_k = a_{k-1} * (4v^2 - (2k-1)^2) / (8k)
    coefficients = [1.0]
    for k in range(1, _KVE_ASYMP_NTERMS + 1):
        coefficients.append(
            coefficients[-1] * (4.0 * v * v - (2.0 * k - 1.0) ** 2) / (8.0 * k)
        )
    result = jnp.polyval(jnp.asarray(coefficients[::-1]), 1.0 / z)
    return jnp.sqrt(jnp.pi / (2.0 * z)) * result


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def kv_jax(v, z):
    """Compute the modified Bessel function of the second kind of integer order.

    Uses a power series for small z and an asymptotic expansion for large z.
    Pure JAX implementation — fully compatible with ``jax.vmap`` and ``jax.jit``.

    Args:
        v: integer order of the Bessel function
        z: real positive argument
    """
    return jnp.where(
        z < _KV_SWITCHOVER,
        _kv_series(v, z),
        _kve_asymptotic(v, z) * jnp.exp(-z),
    )


@kv_jax.defjvp
def kv_jax_jvp(v, primals, tangents):
    """Custom JVP rule for the modified Bessel function of the second kind."""
    (z,) = primals
    (dz,) = tangents
    kv_val = kv_jax(v, z)
    dkv_dz = -0.5 * (kv_jax(v - 1, z) + kv_jax(v + 1, z))
    return kv_val, dkv_dz * dz


dkv_jax = jax.grad(kv_jax, argnums=1)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def kve_jax(v, z):
    """Compute the exponentially scaled modified Bessel function: kve(v, z) = kv(v, z) * exp(z).

    Uses a pure JAX implementation that switches between power series (small z)
    and asymptotic expansion (large z) — no scipy callbacks, fully
    compatible with ``jax.vmap`` and ``jax.jit``.

    Avoids underflow for large z where kv(v, z) would underflow to 0.
    """
    return jnp.where(
        z < _KV_SWITCHOVER,
        _kv_series(v, z) * jnp.exp(z),
        _kve_asymptotic(v, z),
    )


@kve_jax.defjvp
def kve_jax_jvp(v, primals, tangents):
    """Custom JVP rule for the exponentially scaled modified Bessel function.

    d/dz [kv(v,z)*exp(z)] = [-0.5*(kv(v-1,z)+kv(v+1,z)) + kv(v,z)] * exp(z)
                           = -0.5*(kve(v-1,z)+kve(v+1,z)) + kve(v,z)
    """
    (z,) = primals
    (dz,) = tangents
    kve_val = kve_jax(v, z)
    dkve_dz = -0.5 * (kve_jax(v - 1, z) + kve_jax(v + 1, z)) + kve_val
    return kve_val, dkve_dz * dz
