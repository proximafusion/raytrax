import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import factorial

from raytrax.physics import quantities
from raytrax.physics.dielectric_tensor import (
    a_shkarofsky,
    b_shkarofsky,
    cold_dielectric_tensor,
    weakly_relativistic_dielectric_tensor,
)
from raytrax.physics.dispersion import (
    _dispersion_appleton_hartee,
    dispersion_tensor_stix,
)

jax.config.update("jax_enable_x64", True)
_MACHINE_PRECISION = float(np.finfo(float).eps)


def _a_krivenski_orefice(s, k):
    if k < 0:
        return 0.0
    abs_s = abs(s)
    term1 = (-1) ** k
    term2 = factorial(2 * (abs_s + k))
    term3 = (0.5) ** (2 * (abs_s + k))
    term4 = (factorial(abs_s + k)) ** 2
    term5 = factorial(2 * abs_s + k)
    term6 = factorial(k)
    result = (term1 * term2 * term3) / (term4 * term5 * term6)
    return result


def _b_krivenski_orefice(s, k):
    if k < 0:
        return 0.0
    if s == 0:
        return _a_krivenski_orefice(1, k - 2)
    abs_s = abs(s)
    part1 = _a_krivenski_orefice(s - 1, k)
    part2 = _a_krivenski_orefice(s + 1, k - 2)
    frac = (abs_s + k - 1) / (abs_s + k)
    part3 = 2 * frac * _a_krivenski_orefice(s, k - 1)
    return 0.25 * (part1 + part2 - part3)


@pytest.mark.parametrize("s", [0, 1, 2])
@pytest.mark.parametrize("k", [0, 1, 2])
def test_a(s, k):
    """Proving that a in Krivenski-Orefice is related to a in Shkarofsky like:

    .. math::
        a_S(s, k) = (s + k)! 2^{s + k} a_{KO}(s, k)
    """
    np.testing.assert_allclose(
        a_shkarofsky(s, k),
        factorial(s + k) * 2 ** (s + k) * _a_krivenski_orefice(s, k),
        rtol=1e-9,
        atol=0,
    )


@pytest.mark.parametrize(
    "s,k", [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
)
def test_b(s, k):
    """Test that b/a is invariant across the two definitions."""
    np.testing.assert_allclose(
        b_shkarofsky(s, k),
        factorial(s + k) * 2 ** (s + k) * _b_krivenski_orefice(s, k),
        rtol=1e-9,
        atol=0,
    )


def test_weakly_relativistic_dielectric_tensor():
    epsilon = weakly_relativistic_dielectric_tensor(
        frequency=230.0,
        plasma_frequency=260.0,
        cyclotron_frequency=232.0,
        thermal_velocity=quantities.normalized_electron_thermal_velocity(
            electron_temperature_keV=5.0
        ),
        refractive_index_para=0.5,
        max_s=1,
        max_k=1,
    )
    assert isinstance(epsilon, jax.Array)
    assert epsilon.shape == (3, 3)
    assert epsilon.dtype == jnp.complex128
    np.testing.assert_allclose(
        epsilon[0, 1], -epsilon[1, 0], rtol=0, atol=_MACHINE_PRECISION
    )
    np.testing.assert_allclose(
        epsilon[1, 2], -epsilon[2, 1], rtol=0, atol=_MACHINE_PRECISION
    )
    np.testing.assert_allclose(
        epsilon[0, 2], epsilon[2, 0], rtol=0, atol=_MACHINE_PRECISION
    )


def test_weakly_relativistic_converges_to_cold():
    """The KO warm tensor must approach the cold tensor element-wise as T → 0.

    Both functions use the KO electron-sign convention (Y_e = −|Y| < 0),
    so all nine elements — including the off-diagonal imaginary parts — must
    converge to the same values as T → 0.
    """
    # Use T = 1e-4 keV (v_th/c ≈ 2e-4) and max_s=2, max_k=2 to ensure adequate
    # convergence far from resonance.  T = 1e-8 keV causes numerical overflow in
    # the Shkarofsky recurrence at this extreme of mu = 2/v_th².
    frequency = 2.0e8  # Hz
    plasma_frequency = 1.0e8  # Hz
    cyclotron_frequency = 5.0e8  # Hz — Y = 2.5, far from every harmonic
    refractive_index_para = 0.5
    refractive_index_perp = 0.3

    eps_cold = cold_dielectric_tensor(
        frequency=frequency,
        plasma_frequency=plasma_frequency,
        cyclotron_frequency=cyclotron_frequency,
    )
    eps_wr = weakly_relativistic_dielectric_tensor(
        frequency=frequency,
        plasma_frequency=plasma_frequency,
        cyclotron_frequency=cyclotron_frequency,
        thermal_velocity=quantities.normalized_electron_thermal_velocity(
            electron_temperature_keV=1e-4
        ),
        refractive_index_para=refractive_index_para,
        refractive_index_perp=refractive_index_perp,
        max_s=2,
        max_k=2,
    )

    # Off-diagonal 1–3 and 2–3 blocks vanish in the cold limit
    for i, j in [(0, 2), (1, 2), (2, 0), (2, 1)]:
        np.testing.assert_allclose(
            eps_wr[i, j], 0, rtol=0, atol=1e-4, err_msg=f"eps_wr[{i},{j}] should vanish"
        )

    # Diagonal: S = (R+L)/2 and P = 1−X must match the cold values
    np.testing.assert_allclose(
        eps_wr[0, 0].real,
        eps_cold[0, 0].real,
        rtol=1e-3,
        err_msg="S element (real part) should match cold",
    )
    np.testing.assert_allclose(
        eps_wr[1, 1].real,
        eps_cold[1, 1].real,
        rtol=1e-3,
        err_msg="S element (real part) should match cold",
    )
    np.testing.assert_allclose(
        eps_wr[2, 2].real,
        eps_cold[2, 2].real,
        rtol=1e-3,
        err_msg="P element (real part) should match cold",
    )

    # Anti-Hermitian part (absorption) must vanish far from resonance
    for i in range(3):
        np.testing.assert_allclose(
            eps_wr[i, i].imag,
            0,
            atol=1e-4,
            err_msg=f"ε_warm[{i},{i}].imag should be ~0",
        )

    # Both use KO convention: off-diagonal D must converge to the same value
    np.testing.assert_allclose(
        float(eps_wr[0, 1].imag),
        float(eps_cold[0, 1].imag),
        rtol=1e-3,
        err_msg="ε[0,1].imag should match cold D value",
    )
    assert float(eps_wr[0, 1].imag) * float(eps_cold[0, 1].imag) > 0, (
        "ε_warm[0,1].imag and ε_cold[0,1].imag must have the same sign "
        "(both use KO electron-sign convention)"
    )


def test_weakly_relativistic_converges_with_larmor_order():
    """Adding higher orders in the Larmor radius expansion must change the tensor
    less and less for small k_perp * rho, near the second harmonic resonance."""
    kwargs = dict(
        frequency=140e9,
        plasma_frequency=63.5e9,
        cyclotron_frequency=0.52 * 140e9,
        thermal_velocity=quantities.normalized_electron_thermal_velocity(
            electron_temperature_keV=10.0
        ),
        refractive_index_para=0.8,
        refractive_index_perp=0.4,
    )
    eps = [
        weakly_relativistic_dielectric_tensor(max_s=order, max_k=order, **kwargs)
        for order in (2, 3, 4)
    ]
    np.testing.assert_allclose(eps[1], eps[0], rtol=0, atol=1e-3)
    np.testing.assert_allclose(eps[2], eps[1], rtol=0, atol=1e-5)


def test_weakly_relativistic_s0_terms_accumulate():
    """The s = 0 contributions to D_22 and D_23 are sums over k; increasing max_k
    with max_s fixed must only add small corrections, not replace earlier terms."""
    kwargs = dict(
        frequency=140e9,
        plasma_frequency=63.5e9,
        cyclotron_frequency=0.52 * 140e9,
        thermal_velocity=quantities.normalized_electron_thermal_velocity(
            electron_temperature_keV=10.0
        ),
        refractive_index_para=0.8,
        refractive_index_perp=0.4,
        max_s=3,
    )
    eps_k3 = weakly_relativistic_dielectric_tensor(max_k=3, **kwargs)
    eps_k4 = weakly_relativistic_dielectric_tensor(max_k=4, **kwargs)
    for i, j in [(1, 1), (1, 2), (2, 2)]:
        np.testing.assert_allclose(
            eps_k4[i, j], eps_k3[i, j], rtol=0, atol=1e-5, err_msg=f"eps[{i},{j}]"
        )


@pytest.mark.parametrize("mode", ["X", "O"])
def test_dispersion_invariant_under_d_sign_flip(mode):
    """The dispersion relation det(Λ) = 0 is invariant under D → −D.

    D enters the dispersion tensor only through off-diagonal imaginary elements.
    The determinant of the dispersion tensor depends on D² (never on D linearly),
    so flipping the sign of D cannot change the zeros N².  This is a general
    mathematical property of the Stix-form dispersion tensor.
    """
    frequency = 200e9
    plasma_frequency = 50e9
    cyclotron_frequency = 400e9  # Y = 2, far from resonance
    Y = cyclotron_frequency / frequency
    X = (plasma_frequency / frequency) ** 2
    sin2theta = 0.7

    eps = cold_dielectric_tensor(
        frequency=frequency,
        plasma_frequency=plasma_frequency,
        cyclotron_frequency=cyclotron_frequency,
    )
    # Build a tensor with D flipped
    eps_d_flipped = jnp.array(
        [
            [eps[0, 0], -eps[0, 1], eps[0, 2]],
            [-eps[1, 0], eps[1, 1], eps[1, 2]],
            [eps[2, 0], eps[2, 1], eps[2, 2]],
        ]
    )

    n2 = float(_dispersion_appleton_hartee(X=X, Y=Y, sin2theta=sin2theta, mode=mode))
    n_perp = jnp.sqrt(n2 * sin2theta)
    n_para = jnp.sqrt(n2 * (1 - sin2theta))

    det_orig = float(jnp.linalg.det(dispersion_tensor_stix(n_perp, n_para, eps)).real)
    det_flip = float(
        jnp.linalg.det(dispersion_tensor_stix(n_perp, n_para, eps_d_flipped)).real
    )

    # Flipping D must not change the dispersion relation
    np.testing.assert_allclose(
        det_flip,
        det_orig,
        atol=1e-14,
        err_msg="D-flipped tensor must satisfy same dispersion",
    )


@pytest.mark.parametrize("mode", ["X", "O"])
def test_cold_dielectric_tensor_dispersion(mode):
    """Check that the solution of the dispersion relation using the cold dielectric
    tensor satisfies the Appleton-Hartree equation."""
    frequency = 200e9
    plasma_frequency = 100e9
    cyclotron_frequency = 220e9
    dielectric_tensor = cold_dielectric_tensor(
        frequency=frequency,
        plasma_frequency=plasma_frequency,
        cyclotron_frequency=cyclotron_frequency,
    )
    X = plasma_frequency**2 / frequency**2
    Y = cyclotron_frequency / frequency
    tantheta = 3.0
    sin2theta = tantheta**2 / (1 + tantheta**2)
    n2 = _dispersion_appleton_hartee(X=X, Y=Y, sin2theta=sin2theta, mode=mode)
    n_para = jnp.sqrt(n2) * jnp.sqrt(1 - sin2theta)
    n_perp = jnp.sqrt(n2) * jnp.sqrt(sin2theta)
    dispersion_tensor = dispersion_tensor_stix(
        refractive_index_perp=n_perp,
        refractive_index_para=n_para,
        dielectric_tensor=dielectric_tensor,
    )
    s = jnp.linalg.svd(dispersion_tensor, compute_uv=False)
    # check that the matrix has a singular value
    print(s)
    np.testing.assert_allclose(s[-1], 0, rtol=0, atol=_MACHINE_PRECISION)


@pytest.mark.parametrize("n_par", [0.0, 0.0625, 0.5])
def test_weakly_relativistic_finite_and_differentiable_at_zero_alpha(n_par):
    """At exact alpha_{-2} = 0 (phi = 0), the warm tensor and its gradients stay finite."""
    from raytrax.physics import power_flux

    frequency = 128e9
    plasma_frequency = 64e9
    cyclotron_frequency = frequency * (1.0 - n_par**2 / 2.0) / 2.0
    thermal_velocity = quantities.normalized_electron_thermal_velocity(5.0)
    n_perp = 0.7

    def eps_fn(f_ce, np_val):
        return weakly_relativistic_dielectric_tensor(
            frequency=frequency,
            plasma_frequency=plasma_frequency,
            cyclotron_frequency=f_ce,
            thermal_velocity=thermal_velocity,
            refractive_index_para=np_val,
            refractive_index_perp=n_perp,
            max_s=2,
            max_k=2,
        )

    eps = eps_fn(cyclotron_frequency, n_par)
    assert np.all(np.isfinite(eps))

    # Matches the limit from slightly off resonance
    eps_plus = eps_fn(cyclotron_frequency * (1.0 + 1e-9), n_par)
    eps_minus = eps_fn(cyclotron_frequency * (1.0 - 1e-9), n_par)
    np.testing.assert_allclose(eps, 0.5 * (eps_plus + eps_minus), rtol=1e-6, atol=1e-12)

    # Reverse-mode and forward-mode derivatives w.r.t. f_ce and n_par match finite diffs
    def scalar_eps(f_ce, np_val):
        m = eps_fn(f_ce, np_val)
        return jnp.real(m[0, 0] + m[1, 1] + m[2, 2]) + jnp.imag(m[0, 1])

    grad_fce, grad_npar = jax.grad(scalar_eps, argnums=(0, 1))(
        cyclotron_frequency, n_par
    )
    _, jvp_fce = jax.jvp(lambda x: scalar_eps(x, n_par), (cyclotron_frequency,), (1.0,))
    h_fce = 1e-6 * cyclotron_frequency
    fd_fce = (
        scalar_eps(cyclotron_frequency + h_fce, n_par)
        - scalar_eps(cyclotron_frequency - h_fce, n_par)
    ) / (2.0 * h_fce)
    h_np = 1e-6
    fd_npar = (
        scalar_eps(cyclotron_frequency, n_par + h_np)
        - scalar_eps(cyclotron_frequency, n_par - h_np)
    ) / (2.0 * h_np)

    np.testing.assert_allclose(grad_fce, fd_fce, rtol=1e-5, atol=1e-15)
    np.testing.assert_allclose(jvp_fce, fd_fce, rtol=1e-5, atol=1e-15)
    np.testing.assert_allclose(grad_npar, fd_npar, rtol=1e-5, atol=1e-8)

    # Warm power flux differentiates weakly_relativistic_dielectric_tensor w.r.t. N
    pf = power_flux.power_flux_vector_stix(
        refractive_index_perp=n_perp,
        refractive_index_para=n_par,
        frequency=frequency,
        plasma_frequency=plasma_frequency,
        cyclotron_frequency=cyclotron_frequency,
        thermal_velocity=thermal_velocity,
        mode="X",
        max_s=2,
        max_k=2,
    )
    pf_near = power_flux.power_flux_vector_stix(
        refractive_index_perp=n_perp,
        refractive_index_para=n_par,
        frequency=frequency,
        plasma_frequency=plasma_frequency,
        cyclotron_frequency=cyclotron_frequency * (1.0 + 1e-9),
        thermal_velocity=thermal_velocity,
        mode="X",
        max_s=2,
        max_k=2,
    )
    assert np.all(np.isfinite(pf))
    np.testing.assert_allclose(pf, pf_near, rtol=1e-5, atol=1e-7)
