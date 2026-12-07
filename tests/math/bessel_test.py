import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import jv as scipy_jv
from scipy.special import kv as scipy_kv
from scipy.special import kve as scipy_kve

from raytrax.math.bessel import jv_jax, jv_series_q, kv_jax, kve_jax
from raytrax.physics import absorption, quantities

jax.config.update("jax_enable_x64", True)
_MACHINE_PRECISION = float(jnp.finfo(float).eps)


@pytest.mark.parametrize("v", [0, 1, 5, -1])
@pytest.mark.parametrize("z", [0.0, 1.0, 2.0, 5.0, 10.0])
def test_jv_jax_real(v, z):
    z_jax = jnp.float64(z)
    # The pure-JAX series implementation loses some precision for large z due to
    # cancellation in the alternating series.  For z <= 2 (the application range)
    # the error is < 1e-15; at z = 10 it reaches ~1e-12.
    np.testing.assert_allclose(jv_jax(v, z_jax), scipy_jv(v, z), rtol=0, atol=1e-11)


@pytest.mark.parametrize("v", [0, 1, 2, 3])
def test_jv_jax_matches_scipy_in_application_range(v):
    # k_perp rho stays below 2 on the public test rays.
    z = jnp.linspace(0, 2, 401)
    got = np.asarray(jax.vmap(lambda zi: jv_jax(v, zi))(z))
    np.testing.assert_allclose(got, scipy_jv(v, z), rtol=0, atol=1e-15)


@pytest.mark.parametrize("v", [0, 1, 5])
def test_jv_jax_derivative(v):
    z = jnp.linspace(-10, 10, 2000, dtype=jnp.float64)
    dx = z[1] - z[0]

    def jv_scalar(zi):
        return jv_jax(v, zi)

    value = jv_scalar(z)

    derivative = jax.vmap(jax.grad(jv_scalar))(z)

    expected_derivative = (value[2:] - value[:-2]) / (2 * dx)

    np.testing.assert_allclose(derivative[1:-1], expected_derivative, rtol=0, atol=0.01)


@pytest.mark.parametrize("v", [0, 1, 5, -1])
@pytest.mark.parametrize("z", [1.0, 2.0, 5.0, 10.0])  # Note: kv not defined at z=0
def test_kv_jax_real(v, z):
    z_complex = jnp.float64(z)
    # Series + recurrence methods accumulate numerical errors, so we use a more
    # realistic tolerance than machine precision
    np.testing.assert_allclose(
        kv_jax(v, z_complex), scipy_kv(v, z_complex), rtol=1e-11, atol=1e-13
    )


@pytest.mark.parametrize("v", [0, 1, 5])
def test_kv_jax_derivative(v):
    # Avoiding small z values where kv can diverge
    z = jnp.linspace(0.5, 10, 2000, dtype=jnp.float64)
    dx = z[1] - z[0]

    def kv_scalar(zi):
        return kv_jax(v, zi)

    value = kv_scalar(z)

    derivative = jax.vmap(jax.grad(kv_scalar))(z)

    # Finite difference for comparison
    expected_derivative = (value[2:] - value[:-2]) / (2 * dx)

    # Check only for the inner points and with relatively loose tolerance
    np.testing.assert_allclose(derivative[1:-1], expected_derivative, rtol=1e-3, atol=0)


@pytest.mark.parametrize("v", [0, 1, 2, 5, -1])
@pytest.mark.parametrize("z", [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0])
def test_kve_jax_real(v, z):
    z_complex = jnp.float64(z)
    # For small z (< switchover), we use series which has limited precision
    # For large z (>= switchover), asymptotic expansion is very accurate
    if z < 10.0:
        np.testing.assert_allclose(
            kve_jax(v, z_complex), scipy_kve(v, z_complex), rtol=1e-11, atol=1e-13
        )
    elif z == 10.0:
        # At the switchover boundary, asymptotic expansion is less accurate
        np.testing.assert_allclose(
            kve_jax(v, z_complex), scipy_kve(v, z_complex), rtol=1e-9, atol=1e-10
        )
    else:
        # For z > 10, asymptotic expansion is accurate to near machine precision
        np.testing.assert_allclose(
            kve_jax(v, z_complex), scipy_kve(v, z_complex), rtol=1e-13, atol=1e-15
        )


@pytest.mark.parametrize("v", [0, 1, 5])
def test_kve_jax_derivative(v):
    # Test with a range that includes large values where kve is useful
    z = jnp.linspace(0.5, 20, 2000, dtype=jnp.float64)
    dx = z[1] - z[0]

    def kve_scalar(zi):
        return kve_jax(v, zi)

    value = kve_scalar(z)

    derivative = jax.vmap(jax.grad(kve_scalar))(z)

    # Finite difference for comparison
    expected_derivative = (value[2:] - value[:-2]) / (2 * dx)

    # Check only for the inner points with relatively loose tolerance
    # Higher order Bessel functions have steeper derivatives near small z, so need higher atol
    np.testing.assert_allclose(
        derivative[1:-1], expected_derivative, rtol=1e-3, atol=5e2
    )


@pytest.mark.parametrize("v", [-5, -1, 0, 1, 2, 3, 5, 10])
def test_jv_jax_large_argument(v):
    """jv_jax stays accurate beyond the ascending power-series range."""
    z = jnp.array(
        [
            -100.0,
            -25.0,
            6.0,
            7.99,
            8.0,
            8.01,
            10.0,
            15.0,
            20.0,
            25.0,
            40.0,
            100.0,
            1000.0,
        ]
    )
    got = np.asarray(jax.vmap(lambda zi: jv_jax(v, zi))(z))
    np.testing.assert_allclose(got, scipy_jv(v, np.asarray(z)), rtol=0, atol=1e-13)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 5, 10])
def test_jv_series_q_and_gradient_across_regimes(order):
    """jv_series_q and its derivative match S_n(q) and -S_{n+1}(q) for all q >= 0."""
    q = jnp.array(
        [
            0.0,
            1e-6,
            4.0,
            15.99,
            16.0,
            16.01,
            24.99,
            25.0,
            25.01,
            100.0,
            400.0,
            2500.0,
        ]
    )
    got = np.asarray(jax.vmap(lambda qi: jv_series_q(order, qi))(q))
    q_np = np.asarray(q)
    half_z = np.sqrt(q_np)
    expected = np.where(
        q_np == 0.0,
        1.0 / math.factorial(order),
        scipy_jv(order, 2.0 * half_z) / np.where(q_np == 0.0, 1.0, half_z**order),
    )
    # Absolute scale of S_n(q) = J_n(2*sqrt(q)) / sqrt(q)^n shrinks like q^{-n/2 - 1/4};
    # multiply back by sqrt(q)^n to check error on the J_n scale.
    scale = np.where(q_np == 0.0, 1.0, half_z**order)
    np.testing.assert_allclose(got * scale, expected * scale, rtol=0, atol=1e-13)

    # Exact identity: d/dq S_n(q) = -S_{n+1}(q), including at q = 0 and regime boundaries.
    grad_got = np.asarray(jax.vmap(jax.grad(lambda qi: jv_series_q(order, qi)))(q))
    grad_expected = -np.asarray(jax.vmap(lambda qi: jv_series_q(order + 1, qi))(q))
    assert np.all(np.isfinite(grad_got))
    grad_scale = np.where(q_np == 0.0, 1.0, half_z ** (order + 1))
    np.testing.assert_allclose(
        grad_got * grad_scale, grad_expected * grad_scale, rtol=0, atol=1e-13
    )
    # Very large q must not overflow the unused ascending-series branch in VJP.
    assert np.isfinite(float(jax.grad(lambda qi: jv_series_q(order, qi))(1e16)))


def test_resonance_integral_stable_at_large_larmor_argument():
    """Large Larmor arguments on the quadrature tail do not blow up the resonance integral.

    At reactor temperatures and high N_perp (still below the default upper-hybrid
    cap of 10), the Gauss-Legendre tail reaches k_perp * rho_L > 30. An ascending
    power series for J_n blows up there faster than the Maxwell-Juettner factor
    decays, inflating the resonance integral by orders of magnitude.
    """
    harmonic_index = 3
    frequency = 140e9
    cyclotron_frequency = frequency * 1.05 / harmonic_index
    n_para = 0.9
    n_perp = 9.5
    thermal_velocity = float(quantities.normalized_electron_thermal_velocity(15.0))
    pol = jnp.array([1.0 + 0j, 1j, 0.0 + 0j]) / jnp.sqrt(2.0)

    got = float(
        absorption.compute_resonance_integral(
            harmonic_index=harmonic_index,
            cyclotron_frequency=cyclotron_frequency,
            frequency=frequency,
            refractive_index_para=n_para,
            refractive_index_perp=n_perp,
            polarization_vector=pol,
            thermal_velocity=thermal_velocity,
        )
    )

    # Reference quadrature using scipy.special.jv on the exact same Gauss-Legendre grid.
    nY = harmonic_index * cyclotron_frequency / frequency
    low_gamma_end, extent, _ = absorption._resonance_bounds(
        nY, n_para, thermal_velocity
    )
    mu = 2.0 / thermal_velocity**2
    n_decay, n_nodes = absorption._resonance_quadrature(1e-14, harmonic_index)
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    window = min(float(extent), n_decay / (mu * abs(n_para)))
    u_min = float(low_gamma_end)
    u_max = u_min + window
    half_width = 0.5 * (u_max - u_min)
    u_grid = half_width * nodes + 0.5 * (u_max + u_min)
    gamma = np.maximum(nY + n_para * u_grid, 1.0)
    u_perp_sq = np.maximum(gamma**2 - u_grid**2 - 1.0, 0.0)
    u_perp = np.sqrt(u_perp_sq)
    kappa = n_perp * frequency / cyclotron_frequency
    z = -kappa * u_perp
    jn = scipy_jv(-harmonic_index, z)
    jnp_val = 0.5 * (
        scipy_jv(-harmonic_index - 1, z) - scipy_jv(-harmonic_index + 1, z)
    )
    pi_vec = np.stack(
        [
            -harmonic_index * jn / z,
            1j * jnp_val,
            (u_grid / u_perp) * jn,
        ],
        axis=-1,
    )
    dql = u_perp_sq * np.abs(pi_vec @ np.asarray(pol)) ** 2
    k2 = float(scipy_kve(2, mu))
    df_dgamma = -mu * (mu / (4.0 * np.pi * k2)) * np.exp(-mu * (gamma - 1.0))
    expected = float(half_width * np.dot(weights, dql * df_dgamma))

    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=0)
