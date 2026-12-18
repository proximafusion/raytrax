import jax
import numpy as np
from scipy.integrate import quad_vec

from raytrax.math import shkarofsky

jax.config.update("jax_enable_x64", True)

_MACHINE_PRECISION = float(np.finfo(float).eps)

# Test data generated using https://github.com/LeiShi/Synthetic-Diagnostics-Platform/
# phi, psi, F_{q+1/2}(phi, psi)

TEST_DATA_F12 = [
    (-10, 0.0, (-0.010050769437519707 + 6.593662989359227e-45j)),
    (-10, -10, (-0.002503136792640365 + 0.0886226925452758j)),
    (-10, -1, (-0.010154979888846649 + 5.884260710583213e-37j)),
    (-10, 10, (-0.002503136792640365 + 0.0886226925452758j)),
    (-10, 1, (-0.010154979888846649 + 5.884260710583213e-37j)),
    (-1, 0.0, (-1.0761590138255368 + 0.6520493321732922j)),
    (-1, -10, (0.010260294560234431 + 5.884260710583213e-36j)),
    (-1, -1, (-0.30134038892379195 + 0.9024587377928238j)),
    (-1, 10, (0.010260294560234431 + 5.884260710583213e-36j)),
    (-1, 1, (-0.30134038892379195 + 0.9024587377928238j)),
    (10, 0.0, (-0.010050769437519707 - 6.593662989359227e-45j)),
    (10, -10, (-0.002503136792640365 - 0.0886226925452758j)),
    (10, -1, (-0.010154979888846649 - 5.884260710583213e-37j)),
    (10, 10, (-0.002503136792640365 - 0.0886226925452758j)),
    (10, 1, (-0.010154979888846649 - 5.884260710583213e-37j)),
    (1, 0.0, (-1.0761590138255368 - 0.6520493321732922j)),
    (1, -10, (0.010260294560234431 - 5.884260710583213e-36j)),
    (1, -1, (-0.30134038892379195 - 0.9024587377928238j)),
    (1, 10, (0.010260294560234431 - 5.884260710583213e-36j)),
    (1, 1, (-0.30134038892379195 - 0.9024587377928238j)),
    ((-0 - 10j), 0.0, (0.009950731878244697 - 0j)),
    ((-0 - 10j), -10, (0.005012405099081152 - 0j)),
    ((-0 - 10j), -1, (0.009854545575166438 - 0j)),
    ((-0 - 10j), 10, (0.005012405099081152 - 0j)),
    ((-0 - 10j), 1, (0.009854545575166438 - 0j)),
    ((-0 - 1j), 0.0, (0.757872156141312 - 0j)),
    ((-0 - 1j), -10, (0.010049711537118873 - 0j)),
    ((-0 - 1j), -1, (0.5401450401487555 - 0j)),
    ((-0 - 1j), 10, (0.010049711537118873 - 0j)),
    ((-0 - 1j), 1, (0.5401450401487555 - 0j)),
    (10j, 0.0, (-9.529127159394277e42 + 0j)),
    (10j, -10, (-0.16769112903689334 + 0j)),
    (10j, -1, (-1.430560222922888e42 + 0j)),
    (10j, 10, (-0.16769112903689334 + 0j)),
    (10j, 1, (-1.430560222922888e42 + 0j)),
    (1j, 0.0, (-8.878186033256132 + 0j)),
    (1j, -10, (0.010049711537118873 + 0j)),
    (1j, -1, (2.015347166109017 + 0j)),
    (1j, 10, (0.010049711537118873 + 0j)),
    (1j, 1, (2.015347166109017 + 0j)),
]

TEST_DATA_F32 = [
    (-10, 0.0, (-0.010153887503941306 + 1.3187325978718453e-42j)),
    (-10, -10, (0.002503136792640365 + 0.0886226925452758j)),
    (-10, -1, (-0.010260294560234431 + 5.884260710583213e-36j)),
    (-10, 10, (0.002503136792640365 + 0.0886226925452758j)),
    (-10, 1, (-0.010260294560234431 + 5.884260710583213e-36j)),
    (-1, 0.0, (-0.1523180276510736 + 1.3040986643465844j)),
    (-1, -10, (0.010154979888846649 + 5.884260710583213e-37j)),
    (-1, -1, (0.30134038892379195 + 0.8699951131126921j)),
    (-1, 10, (0.010154979888846649 + 5.884260710583213e-37j)),
    (-1, 1, (0.30134038892379195 + 0.8699951131126921j)),
    (10, 0.0, (-0.010153887503941306 - 1.3187325978718453e-42j)),
    (10, -10, (0.002503136792640365 - 0.0886226925452758j)),
    (10, -1, (-0.010260294560234431 - 5.884260710583213e-36j)),
    (10, 10, (0.002503136792640365 - 0.0886226925452758j)),
    (10, 1, (-0.010260294560234431 - 5.884260710583213e-36j)),
    (1, 0.0, (-0.1523180276510736 - 1.3040986643465844j)),
    (1, -10, (0.010154979888846649 - 5.884260710583213e-37j)),
    (1, -1, (0.30134038892379195 - 0.8699951131126921j)),
    (1, 10, (0.010154979888846649 - 5.884260710583213e-37j)),
    (1, 1, (0.30134038892379195 - 0.8699951131126921j)),
    ((-0 - 10j), 0.0, (0.009853624351060741 - 0j)),
    ((-0 - 10j), -10, (0.004987407441909125 + 0j)),
    ((-0 - 10j), -1, (0.0097592719135322 + 0j)),
    ((-0 - 10j), 10, (0.004987407441909125 - 0j)),
    ((-0 - 10j), 1, (0.0097592719135322 - 0j)),
    ((-0 - 1j), 0.0, (0.48425568771737604 - 0j)),
    ((-0 - 1j), -10, (0.009948720599021858 + 0j)),
    ((-0 - 1j), -1, (0.3690584588490665 + 0j)),
    ((-0 - 1j), 10, (0.009948720599021858 - 0j)),
    ((-0 - 1j), 1, (0.3690584588490665 - 0j)),
    (10j, 0.0, (1.9058254318788555e45 - 0j)),
    (10j, -10, (-0.3045884240445556 - 0j)),
    (10j, -1, (3.200393459084526e43 + 0j)),
    (10j, 10, (-0.3045884240445556 + 0j)),
    (10j, 1, (3.200393459084526e43 - 0j)),
    (1j, 0.0, (19.756372066512263 - 0j)),
    (1j, -10, (0.009948720599021858 + 0j)),
    (1j, -1, (3.5924339104403784 + 0j)),
    (1j, 10, (0.009948720599021858 - 0j)),
    (1j, 1, (3.5924339104403784 - 0j)),
]

TEST_DATA_F52 = [
    (-10, 0.0, (-0.010259166929420378 + 8.791550652478968e-41j)),
    (-10, -10, (0.007484347523396433 + 0.08817957908254943j)),
    (-10, -1, (-0.0103678416045477 + 5.590047675054051e-35j)),
    (-10, 10, (0.007484347523396433 + 0.08817957908254943j)),
    (-10, 1, (-0.0103678416045477 + 5.590047675054051e-35j)),
    (-1, 0.0, (0.5651213148992842 + 0.8693991095643896j)),
    (-1, -10, (0.01005182804615811 + 5.590047675054052e-38j)),
    (-1, -1, (0.547989416614312 + 0.4674611812364778j)),
    (-1, 10, (0.01005182804615811 + 5.590047675054052e-38j)),
    (-1, 1, (0.547989416614312 + 0.4674611812364778j)),
    (10, 0.0, (-0.010259166929420378 - 8.791550652478968e-41j)),
    (10, -10, (0.007484347523396433 - 0.08817957908254943j)),
    (10, -1, (-0.0103678416045477 - 5.590047675054051e-35j)),
    (10, 10, (0.007484347523396433 - 0.08817957908254943j)),
    (10, 1, (-0.0103678416045477 - 5.590047675054051e-35j)),
    (1, 0.0, (0.5651213148992842 - 0.8693991095643896j)),
    (1, -10, (0.01005182804615811 - 5.590047675054052e-38j)),
    (1, -1, (0.547989416614312 - 0.4674611812364778j)),
    (1, 10, (0.01005182804615811 - 5.590047675054052e-38j)),
    (1, 1, (0.547989416614312 - 0.4674611812364778j)),
    ((-0 - 10j), 0.0, (0.00975837659595058 + 0j)),
    ((-0 - 10j), -10, (0.0049626578637093025 + 0j)),
    ((-0 - 10j), -1, (0.009665806526590107 + 0j)),
    ((-0 - 10j), 10, (0.0049626578637093025 + 0j)),
    ((-0 - 10j), 1, (0.009665806526590107 + 0j)),
    ((-0 - 1j), 0.0, (0.34382954152174927 + 0j)),
    ((-0 - 1j), -10, (0.009849759281633702 + 0j)),
    ((-0 - 1j), -1, (0.2753257304267112 + 0j)),
    ((-0 - 1j), 10, (0.009849759281633702 + 0j)),
    ((-0 - 1j), 1, (0.2753257304267112 + 0j)),
    (10j, 0.0, (-1.2705502879192371e47 + 0j)),
    (10j, -10, (0.1792140711571161 + 0j)),
    (10j, -1, (1.2705405499686617e44 + 0j)),
    (10j, 10, (0.1792140711571161 + 0j)),
    (10j, 1, (1.2705405499686617e44 + 0j)),
    (1j, 0.0, (-12.504248044341509 + 0j)),
    (1j, -10, (0.009849759281633702 + 0j)),
    (1j, -1, (-2.811564121329206 + 0j)),
    (1j, 10, (0.009849759281633702 + 0j)),
    (1j, 1, (-2.811564121329206 + 0j)),
]


def _sequence_value(phi, psi, q):
    return shkarofsky._shkarofsky_sequence(psi, phi, q_max=q)[q]


def test_shkarofsky_sequence_f12():
    """Test the Shkarofsky function F_{1/2}."""
    for phi, psi, expected in TEST_DATA_F12:
        result = _sequence_value(phi=phi, psi=psi, q=0)
        np.testing.assert_allclose(
            result,
            expected,
            rtol=1e-10,
            atol=0.0,
            err_msg=f"F_{1 / 2} failed for phi={phi}, psi={psi}",
        )


def test_shkarofsky_sequence_f32():
    """Test the Shkarofsky function F_{3/2}."""
    for phi, psi, expected in TEST_DATA_F32:
        result = _sequence_value(phi=phi, psi=psi, q=1)
        np.testing.assert_allclose(
            result,
            expected,
            rtol=1e-10,
            atol=0.0,
            err_msg=f"F_{3 / 2} failed for phi={phi}, psi={psi}",
        )


def test_shkarofsky_sequence_f52():
    """Test the Shkarofsky function F_{5/2}."""
    for phi, psi, expected in TEST_DATA_F52:
        result = _sequence_value(phi=phi, psi=psi, q=2)
        np.testing.assert_allclose(
            result,
            expected,
            rtol=1e-10,
            atol=0.0,
            err_msg=f"F_{5 / 2} failed for phi={phi}, psi={psi}",
        )


def test_shkarofsky_sequence_f12_small_psi():
    """Check the continuity of F_{1/2} at its base-case threshold (_PSI_TOLERANCE_BASE).

    F_{1/2} uses _PSI_TOLERANCE_BASE (1e-6) to switch between the Z-function
    base-case formula and its psi->0 limit.  Both sides of this threshold must
    agree to machine precision.
    """
    base_limit = shkarofsky._PSI_TOLERANCE_BASE
    epsilon = 1e-10
    value_zero = shkarofsky._shkarofsky_sequence(0.0, 1.0, q_max=0)[0]
    value_epsilon = shkarofsky._shkarofsky_sequence(epsilon, 1.0, q_max=0)[0]
    value_below_limit = shkarofsky._shkarofsky_sequence(
        base_limit - epsilon, 1.0, q_max=0
    )[0]
    value_above_limit = shkarofsky._shkarofsky_sequence(
        base_limit + epsilon, 1.0, q_max=0
    )[0]
    # All four should agree to machine precision: F_{1/2} is smooth and the
    # nonzero branch is exact at psi = base_limit + epsilon.
    np.testing.assert_allclose(
        value_zero,
        value_epsilon,
        rtol=0,
        atol=_MACHINE_PRECISION,
    )
    np.testing.assert_allclose(
        value_zero,
        value_below_limit,
        rtol=0,
        atol=_MACHINE_PRECISION,
    )
    np.testing.assert_allclose(
        value_above_limit,
        value_zero,
        rtol=0,
        atol=1e-10,
    )


def test_shkarofsky_sequence_f72_perpendicular_limit():
    """The first finite-Doppler correction to F_{7/2} is O(psi²)."""
    value_zero = _sequence_value(phi=1.0, psi=0.0, q=3)
    for psi in (1e-4, 1e-3):
        np.testing.assert_allclose(_sequence_value(1.0, psi, 3), value_zero, rtol=1e-4)


# Reference values for F_{7/2}(phi, psi) computed with the fixed raytrax
# implementation (validated to match the external LeiShi/SDP reference for
# q=0..2 above).  Tuple layout: (phi, psi, expected F_{7/2}).
TEST_DATA_F72 = [
    (-1, 0.0, (0.62604853 + 0.34775964j)),
    (-1, -1, (0.47935626 + 0.16880334j)),
    (-1, 1, (0.47935626 + 0.16880334j)),
    (1, 0.0, (0.62604853 - 0.34775964j)),
    (1, -1, (0.47935626 - 0.16880334j)),
    (1, 1, (0.47935626 - 0.16880334j)),
    (-10, 0.0, (-0.01036668 + 3.5166e-39j)),
    (-10, -10, (0.01239087 + 0.0873j)),
    (10, 0.0, (-0.01036668 - 3.5166e-39j)),
    # Small psi: the critical regime for Bug 2.
    (-1, 1e-3, (0.62604872 + 0.34775953j)),
    (-1, 1e-6, (0.62604853 + 0.34775964j)),
    (1, 1e-3, (0.62604872 - 0.34775953j)),
    (1, 1e-6, (0.62604853 - 0.34775964j)),
]


def test_shkarofsky_sequence_f72_reference_values():
    """F_{7/2} (q=3) must match reference values, including in the small-psi regime."""
    for phi, psi, expected in TEST_DATA_F72:
        result = shkarofsky._shkarofsky_sequence(psi, phi, q_max=3)[3]
        np.testing.assert_allclose(
            result,
            expected,
            rtol=1e-3,
            atol=0.0,
            err_msg=f"F_{{7/2}} failed for phi={phi}, psi={psi}",
        )


def test_high_orders_near_perpendicular():
    """Compare every nonresonant order to its positive Laplace integral."""
    detuning = np.array([0.03, 2.2, 104.397085740589, 500.0, 2.0e4])
    for psi in (0.0, 0.049, 0.052, -0.15, 1.0):
        values = shkarofsky._shkarofsky_sequence(psi, -1j * np.sqrt(detuning), q_max=9)
        for q, actual in enumerate(values[2:], start=2):

            def integrand(t):
                return np.exp(-detuning * t - psi**2 * t / (1 + t)) / (1 + t) ** (
                    q + 0.5
                )

            expected, _ = quad_vec(integrand, 0, np.inf, epsabs=1e-14, epsrel=1e-13)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)
            np.testing.assert_array_equal(np.imag(actual), 0)


def test_high_orders_at_resonance():
    """Resonant values from the Z-function recurrence evaluated with 85 digits."""
    phi = np.sqrt(2.2)
    psi = 0.052
    actual = shkarofsky._shkarofsky_sequence(psi, phi, q_max=9)
    np.testing.assert_allclose(
        actual[7:],
        [
            0.2747071329720739 - 0.031223871260353978j,
            0.2138517378444698 - 0.00915814771125467j,
            0.17295070452625697 - 0.002370169515066041j,
        ],
        rtol=2e-11,
    )

    wing = shkarofsky._shkarofsky_sequence(psi, 12.0, q_max=9)[-1]
    np.testing.assert_allclose(wing.imag, -1.757131055033854e-49, rtol=2e-11, atol=0)


def test_high_orders_continuous_at_the_recurrence_threshold():
    """The expansion in psi² below psi = 1 and the upward recurrence above it agree."""
    limit = shkarofsky._PSI_TOLERANCE_RECUR
    for phi in (np.sqrt(2.2), 4.0, -2j, -7j):
        below = shkarofsky._shkarofsky_sequence(limit * (1 - 1e-12), phi, q_max=9)
        above = shkarofsky._shkarofsky_sequence(limit * (1 + 1e-12), phi, q_max=9)
        np.testing.assert_allclose(below[2:], above[2:], rtol=1e-8, atol=0)


# psi on both sides of the switch to the series at psi = 1; phi resonant (real),
# nonresonant (negative imaginary) and in the range of the downward recurrence.
_JVP_PSI = (0.0, 0.3, 0.999, 1.001, 2.5)
_JVP_PHI = (np.sqrt(2.2), 4.0, 12.0, -0.1j, -2j, -7j, -40j)


def _phi_direction(phi):
    """A tangent of phi along the axis it lies on, as shkarofsky() moves it."""
    return 1.0 + 0j if np.imag(phi) == 0 else -1j


def test_sequence_jvp_matches_autodiff():
    """The derivative identities in _sequence_jvp agree with autodiff of the orders."""
    q_max = 7

    def custom(psi, phi):
        return jax.numpy.stack(shkarofsky._shkarofsky_sequence(psi, phi, q_max=q_max))

    def plain(psi, phi):
        values = shkarofsky._sequence_values(psi, phi, q_max + 1, keep=q_max + 1)
        return jax.numpy.stack(values)

    for psi in _JVP_PSI:
        for phi in _JVP_PHI:
            primals = (np.complex128(psi), np.complex128(phi))
            for tangents in ((1.0 + 0j, 0j), (0j, _phi_direction(phi))):
                tangents = tuple(np.complex128(t) for t in tangents)
                values, derivative = jax.jvp(custom, primals, tangents)
                expected_values, expected = jax.jvp(plain, primals, tangents)
                # Both paths compute the same orders; compiled separately, their rounding
                # differs by up to about 1e-12 after the recurrences.
                np.testing.assert_allclose(values, expected_values, rtol=1e-9)
                np.testing.assert_allclose(
                    derivative,
                    expected,
                    rtol=1e-6,
                    atol=1e-12 * float(np.max(np.abs(expected))),
                    err_msg=f"psi={psi}, phi={phi}, tangents={tangents}",
                )


def test_sequence_gradient_matches_finite_differences():
    """Reverse mode through the custom JVP agrees with central differences."""
    q_max = 7
    weights = np.linspace(1.0, 2.0, q_max + 1)

    def scalar(x, phi_direction):
        psi, t = x
        phi = phi0 + t * phi_direction
        orders = jax.numpy.stack(
            shkarofsky._shkarofsky_sequence(psi + 0j, phi, q_max=q_max)
        )
        return jax.numpy.sum(weights[:, None] * (orders.real + orders.imag))

    step = 1e-6
    for psi in (0.3, 2.5):
        for phi0 in (np.complex128(np.sqrt(2.2)), np.complex128(-7j)):
            direction = _phi_direction(phi0)
            x = np.array([psi, 0.0])
            gradient = jax.grad(scalar)(x, direction)
            for i in range(2):
                dx = np.zeros(2)
                dx[i] = step
                expected = (scalar(x + dx, direction) - scalar(x - dx, direction)) / (
                    2 * step
                )
                np.testing.assert_allclose(gradient[i], expected, rtol=1e-6)


def test_shkarofsky_higher_orders_finite_at_zero_phi():
    """F_{q+1/2}(psi, 0) for q >= 1 is finite and equals its Laplace integral."""
    q_max = 5
    for psi in (0.0, 0.3, 1.0, 3.5):
        actual = shkarofsky._shkarofsky_sequence(psi, 0.0, q_max=q_max)
        for q in range(1, q_max + 1):
            expected, _ = quad_vec(
                lambda t, q=q, psi=psi: (
                    np.exp(-(psi**2) * t / (1 + t)) / (1 + t) ** (q + 0.5)
                ),
                0,
                np.inf,
                epsabs=1e-14,
                epsrel=1e-13,
            )
            np.testing.assert_allclose(
                actual[q],
                expected,
                rtol=1e-11,
                atol=0.0,
                err_msg=f"F_{{{q}+1/2}} failed at phi=0, psi={psi}",
            )


def test_shkarofsky_derivatives_finite_at_zero_alpha():
    """For q >= 2, F_{q+1/2} is C^1 across alpha_s = 0 in both forward and reverse mode."""
    f = 128e9
    w = 2.0 * np.pi * f
    mu = 200.0
    q_max = 5
    for n_par in (0.0, 0.0625, 0.5):
        # Exact alpha_{-2} = n_par^2 / 2 - (1 - (-2) * w_c / w) = 0
        f_ce = f * (1.0 - n_par**2 / 2.0) / 2.0
        w_c = -2.0 * np.pi * f_ce
        psi = n_par * np.sqrt(mu / 2.0)
        dphi2_dwc = -2.0 * mu / w
        dphi2_dnpar = mu * n_par
        dp_dnpar = mu * n_par

        for q in range(2, q_max + 1):

            def fn(wc, np_val, q=q):
                return shkarofsky.shkarofsky(-2, mu, np_val, w, wc, q_max=q_max)[q].real

            val, jvp_wc = jax.jvp(lambda wc: fn(wc, n_par), (w_c,), (1.0,))
            grad_wc = jax.grad(fn, argnums=0)(w_c, n_par)
            grad_npar = jax.grad(fn, argnums=1)(w_c, n_par)

            # Exact derivatives from the Laplace integral at phi^2 = 0:
            # dF_{q+1/2}/d(phi^2) = F_{q-1/2} - F_{q+1/2},
            # dF_{q+1/2}/d(psi^2) = F_{q+3/2} - F_{q+1/2}.
            exact_dphi2, _ = quad_vec(
                lambda t, q=q, psi=psi: (
                    t * np.exp(-(psi**2) * t / (1 + t)) / (1 + t) ** (q + 0.5)
                ),
                0,
                np.inf,
                epsabs=1e-14,
                epsrel=1e-13,
            )
            exact_dp, _ = quad_vec(
                lambda t, q=q, psi=psi: (
                    -(t / (1 + t))
                    * np.exp(-(psi**2) * t / (1 + t))
                    / (1 + t) ** (q + 0.5)
                ),
                0,
                np.inf,
                epsabs=1e-14,
                epsrel=1e-13,
            )
            expected_wc = exact_dphi2 * dphi2_dwc
            expected_npar = exact_dp * dp_dnpar + exact_dphi2 * dphi2_dnpar

            assert np.isfinite(val)
            np.testing.assert_allclose(jvp_wc, expected_wc, rtol=1e-10, atol=1e-20)
            np.testing.assert_allclose(grad_wc, expected_wc, rtol=1e-10, atol=1e-20)
            np.testing.assert_allclose(grad_npar, expected_npar, rtol=1e-10, atol=1e-12)
