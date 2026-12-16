"""Tests for the raytrax.api module."""

import functools
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from raytrax.api import (
    _N_INTERP,
    _bin_power_deposition,
    _bin_volumes,
    _deposition_stats,
    trace,
)
from raytrax.equilibrium.fourier import dvolume_drho
from raytrax.equilibrium.interpolate import (
    MagneticConfiguration,
    build_electron_density_profile_interpolator,
    build_electron_temperature_profile_interpolator,
    build_magnetic_field_interpolator,
    build_rho_interpolator,
)
from raytrax.examples import w7x
from raytrax.physics import dispersion, quantities
from raytrax.tracer import solver
from raytrax.tracer.buffers import Interpolators
from raytrax.tracer.ray import RaySetting
from raytrax.types import Beam, RadialProfiles, TracerSettings


def test_from_vmec_wout_w7x(w7x_wout):
    """Test the MagneticConfiguration.from_vmec_wout classmethod with the W7-X equilibrium."""
    # Generate the interpolator
    interpolator = MagneticConfiguration.from_vmec_wout(w7x_wout)

    # Check that the interpolator has the expected attributes
    assert hasattr(interpolator, "rphiz")
    assert hasattr(interpolator, "magnetic_field")
    assert hasattr(interpolator, "rho")

    # Check the shapes match
    # The actual shape is (n_r, n_phi, n_z, 3) for rphiz and magnetic_field
    # and (n_r, n_phi, n_z) for rho
    assert interpolator.rphiz.shape == (95, 50, 105, 3)
    assert interpolator.magnetic_field.shape == (95, 50, 105, 3)
    assert interpolator.rho.shape == (95, 50, 105)

    # Check that non-NaN rho values are non-negative
    # Note: rho > 1 is expected for points outside the LCMS (in the vacuum region)
    valid_rho = interpolator.rho[~jnp.isnan(interpolator.rho)]
    assert valid_rho.size > 0, "All rho values are NaN"
    assert jnp.all(valid_rho >= 0.0)
    # Check that we have some points inside the plasma (rho < 1)
    assert jnp.any(valid_rho < 1.0), "No points found inside plasma (rho < 1)"
    # Check that we have some points outside the plasma (rho > 1)
    assert jnp.any(valid_rho > 1.0), "No points found outside plasma (rho > 1)"

    # Verify that the magnetic field has non-zero values
    assert not jnp.all(interpolator.magnetic_field == 0.0)

    # Test that the rphiz coordinates make sense physically
    # For W7-X, R (major radius) should be around 5.5m
    r_values = interpolator.rphiz[..., 0]  # First component is r
    assert jnp.min(r_values) > 0.0  # Should be positive
    assert jnp.max(r_values) < 7.0  # Should be less than ~7m for W7-X

    # Z values should be within reasonable range for W7-X
    z_values = interpolator.rphiz[..., 2]  # Third component is z
    assert jnp.min(z_values) > -1.5  # Lower bound
    assert jnp.max(z_values) < 1.5  # Upper bound


def test_trace_w7x_beam(w7x_wout):
    """Test the trace function with W7-X equilibrium and a specific beam position/direction."""
    # Beam position
    r = 6.50866
    phi = np.deg2rad(-6.56378)
    z = 0.38
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    position = jnp.array([x, y, z])

    # Beam direction starting from W7-X aiming angles
    alpha = np.deg2rad(15.7)
    beta = np.deg2rad(19.7001)
    d_r = -np.cos(alpha) * np.cos(beta)
    d_phi = np.cos(alpha) * np.sin(beta)
    d_z = np.sin(alpha)
    dir_x = d_r * np.cos(phi) - d_phi * np.sin(phi)
    dir_y = d_r * np.sin(phi) + d_phi * np.cos(phi)
    dir_z = d_z
    direction = np.array([dir_x, dir_y, dir_z])
    direction = direction / np.linalg.norm(direction)

    rho = np.linspace(0, 1, 45)
    quadratic_profile = (1 - rho) ** 2
    electron_temperature = 5 * quadratic_profile  # 5 keV on axis
    electron_density = 0.75 * quadratic_profile  # 0.75e20/m³ on axis
    radial_profiles = RadialProfiles(
        rho=rho,
        electron_density=electron_density,
        electron_temperature=electron_temperature,
    )

    beam = Beam(
        position=position,
        direction=direction,
        frequency=140e9,
        mode="O",
        power=1e6,
    )

    interpolator = MagneticConfiguration.from_vmec_wout(w7x_wout)
    result = trace(interpolator, radial_profiles, beam).trimmed()

    assert hasattr(result, "beam_profile")
    assert hasattr(result, "radial_profile")
    assert result.beam_profile is not None
    assert result.radial_profile is not None


@pytest.mark.parametrize("central_temperature_keV", [1.5, 5.0])
def test_default_tolerances_resolve_narrow_deposition(
    w7x_magnetic_configuration, central_temperature_keV
):
    """The default solver settings place a narrow W7-X X2 deposition within 1e-3 in rho.

    A perpendicular launch absorbs within about 1 cm of arc length, which is the hardest
    case for the step-size controller. The reference is the same trace at rtol = 1e-9,
    which is converged to below 1e-6 in rho.
    """
    rho = np.linspace(0, 1, 101)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.6 * (0.1 + 0.9 * (1 - rho**2) ** 0.5),
        electron_temperature=central_temperature_keV
        * (0.05 + 0.95 * (1 - rho**2) ** 1.5),
    ).with_zero_density_at_boundary(0.05)
    beam = Beam(
        position=np.asarray(w7x.PortA.D1.cartesian),
        direction=np.asarray(
            w7x.w7x_aiming_angles_to_direction(5.0, 0.0, w7x.PortA.D1.phi_deg)
        ),
        frequency=140e9,
        mode="X",
        power=1e6,
    )

    result = trace(w7x_magnetic_configuration, profiles, beam).trimmed()
    reference = trace(
        w7x_magnetic_configuration,
        profiles,
        beam,
        settings=TracerSettings(
            relative_tolerance=1e-9, absolute_tolerance=1e-11, max_steps=8192
        ),
    ).trimmed()

    np.testing.assert_allclose(
        result.deposition_rho_mean, reference.deposition_rho_mean, rtol=0, atol=1e-3
    )
    np.testing.assert_allclose(
        result.deposition_rho_std, reference.deposition_rho_std, rtol=0, atol=1e-3
    )


@pytest.mark.parametrize("launch_radius", [4.02, 4.02625, 4.0265])
def test_perpendicular_x2_absorption_in_a_narrow_layer(
    tokamak_magnetic_configuration, launch_radius
):
    """A shift along the same vacuum ray must preserve the power absorbed by X2."""
    rho = jnp.linspace(0.0, 1.0, 101)
    x = jnp.clip((1.0 - rho) / 0.25, 0.0, 1.0)
    profile = x**2 * (3.0 - 2.0 * x)
    profiles = RadialProfiles(rho, 0.35 * profile, 0.1 * profile)
    beam = Beam(
        position=jnp.array([launch_radius, 0.0, 0.0]),
        direction=jnp.array([-1.0, 0.0, 0.0]),
        frequency=140.4e9,
        mode="X",
        power=1e6,
    )
    result = trace(tokamak_magnetic_configuration, profiles, beam)
    assert result.launched_on_hamiltonian
    assert not result.incomplete
    # For this radial ray ds = |dR| and N_perp^2 = RL/S. Spatial quadrature
    # of alpha across the second harmonic in B = 7.5/R gives tau = 1.64524.
    np.testing.assert_allclose(result.absorbed_power_fraction, 0.8070344, atol=5e-4)


@pytest.mark.parametrize("launch_r", [4.025, 4.029])
def test_o_mode_reflects_at_narrow_overdense_layer(
    tokamak_magnetic_configuration, launch_r
):
    """Moving the launch along the same vacuum ray preserves its O-mode turning point."""
    frequency = 70.4e9
    rho = np.linspace(0.0, 1.0, 4001)
    t = np.clip((0.67 - rho) / 0.20, 0.0, 1.0)
    background = 0.44 * t**2 * (3 - 2 * t) + 0.12 * (1 - rho**2) ** 2
    x = np.clip((rho - 0.745) / 0.008, -1.0, 1.0)
    density_ratio = background + 2.4 * np.cos(0.5 * np.pi * x) ** 2
    critical_density = (frequency / quantities.electron_plasma_frequency(1.0)) ** 2
    profiles = RadialProfiles(
        rho, critical_density * density_ratio, 3.0 * (1 - rho**2) + 0.2
    )
    beam = Beam(
        position=jnp.array([launch_r, 0.0, 0.0]),
        direction=jnp.array([-1.0, 0.0, 0.0]),
        frequency=frequency,
        mode="O",
        power=1e6,
    )
    result = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()
    # N_perp^2 = 1 - n_e/n_crit. Its outer zero is at R = 3.7494761 m.
    radius = np.asarray(result.beam_profile.position)[:, 0]
    np.testing.assert_allclose(radius.min(), 3.7494761, rtol=0, atol=2e-5)
    assert radius[-1] > launch_r
    assert result.launched_on_hamiltonian
    assert not result.incomplete
    assert result.absorbed_power == 0


def test_ray_stays_on_dispersion_surface_with_finite_edge_density(
    tokamak_magnetic_configuration,
):
    """With ne(rho=1) > 0 the ray stays on the cold dispersion surface in the plasma."""
    rho = jnp.linspace(0, 1, 40)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.4 * (1 - rho**2) + 0.2,
        electron_temperature=3.0 * (1 - rho**2) + 0.1,
    )
    direction = jnp.array([-1.0, 0.3, 0.2])
    beam = Beam(
        position=jnp.array([3.0 + 1.3, 0.0, 0.0]),  # in vacuum, rho = 1.3
        direction=direction / jnp.linalg.norm(direction),
        frequency=140e9,
        mode="O",
        power=1e6,
    )
    result = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()
    bp = result.beam_profile

    n_vec = np.asarray(bp.refractive_index)
    b_vec = np.asarray(bp.magnetic_field)
    ne = np.asarray(bp.electron_density)
    b_hat = b_vec / np.linalg.norm(b_vec, axis=1, keepdims=True)
    n_para = np.sum(n_vec * b_hat, axis=1)
    n_perp = np.linalg.norm(n_vec - n_para[:, None] * b_hat, axis=1)
    n2_dispersion = dispersion.dispersion_cold(
        refractive_index_perp=n_perp,
        refractive_index_para=n_para,
        frequency=beam.frequency,
        cyclotron_frequency=quantities.electron_cyclotron_frequency(
            np.linalg.norm(b_vec, axis=1)
        ),
        plasma_frequency=quantities.electron_plasma_frequency(ne),
        mode="O",
    )
    in_plasma = ne > 0.1
    assert in_plasma.sum() > 5
    h = np.sum(n_vec**2, axis=1) - np.asarray(n2_dispersion)
    # The step-size control rejects steps that jump over the density ramp.
    np.testing.assert_array_less(np.abs(h[in_plasma]), 1e-3)


def test_finite_edge_density_matches_converged_trace(tokamak_magnetic_configuration):
    """At default settings, a ray entering a plasma with ne(rho=1) > 0 matches a
    converged trace, and R N_phi, conserved in an axisymmetric field, stays constant.
    """
    rho = jnp.linspace(0, 1, 40)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.4 * (1 - rho**2) + 0.2,
        electron_temperature=3.0 * (1 - rho**2) + 0.1,
    )
    direction = jnp.array([-1.0, 0.3, 0.2])
    beam = Beam(
        position=jnp.array([3.0 + 1.3, 0.0, 0.0]),
        direction=direction / jnp.linalg.norm(direction),
        frequency=140e9,
        mode="O",
        power=1e6,
    )
    result = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()
    converged = trace(
        tokamak_magnetic_configuration,
        profiles,
        beam,
        settings=TracerSettings(
            relative_tolerance=1e-7, absolute_tolerance=1e-9, max_step_size=0.005
        ),
    ).trimmed()
    assert not result.incomplete and not converged.incomplete
    np.testing.assert_allclose(result.optical_depth, converged.optical_depth, rtol=5e-3)

    position = np.asarray(result.beam_profile.position)
    n_vec = np.asarray(result.beam_profile.refractive_index)
    r_n_phi = position[:, 0] * n_vec[:, 1] - position[:, 1] * n_vec[:, 0]
    np.testing.assert_allclose(r_n_phi, r_n_phi[0], rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    "mode, angle_deg", [("O", 0.0), ("O", 25.0), ("X", 0.0), ("X", 25.0)]
)
def test_ray_is_reflected_at_its_cutoff(
    tokamak_magnetic_configuration, mode, angle_deg
):
    """An O-mode ray reaching the O cutoff X = 1 and an X-mode ray reaching the R
    cutoff X = 1 - Y turn around and leave the plasma on the side they entered, at
    default settings as well as converged ones, perpendicular and oblique to B.

    140 GHz in the analytic tokamak: the cutoffs lie well outside the second-harmonic
    resonance at R = 3 m, so nothing is absorbed.
    """
    R0 = 3.0
    rho = jnp.linspace(0, 1, 40)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.3 + 3.2 * (1 - rho**2),
        electron_temperature=1.0 * jnp.ones_like(rho),
    )
    angle = np.deg2rad(angle_deg)
    beam = Beam(
        position=jnp.array([R0 + 1.3, 0.0, 0.0]),  # in vacuum, rho = 1.3
        # B is toroidal: the tilt out of the R direction towards phi sets N_par.
        direction=jnp.array([-np.cos(angle), np.sin(angle), 0.0]),
        frequency=140e9,
        mode=mode,
        power=1e6,
    )
    converged = trace(
        tokamak_magnetic_configuration,
        profiles,
        beam,
        settings=TracerSettings(
            relative_tolerance=1e-7,
            absolute_tolerance=1e-9,
            max_step_size=0.002,
            max_steps=65536,
        ),
    ).trimmed()
    result = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()
    for traced in (result, converged):
        assert not traced.incomplete
        bp = traced.beam_profile
        position = np.asarray(bp.position)
        # Reflected: the ray ends on the low-field side where it started.
        assert np.hypot(position[-1, 0], position[-1, 1]) > R0 + 1.0
        X = (
            np.asarray(quantities.electron_plasma_frequency(bp.electron_density))
            / beam.frequency
        ) ** 2
        Y = (
            np.asarray(
                quantities.electron_cyclotron_frequency(
                    np.linalg.norm(bp.magnetic_field, axis=1)
                )
            )
            / beam.frequency
        )
        n_vec = np.asarray(bp.refractive_index)
        b_hat = np.asarray(bp.magnetic_field)
        b_hat = b_hat / np.linalg.norm(b_hat, axis=1, keepdims=True)
        n_para2 = np.sum(n_vec * b_hat, axis=1) ** 2
        # At oblique incidence the X-mode turns around where (1 - Y) N_par^2 = R, i.e.
        # below the perpendicular R cutoff X = 1 - Y.
        cutoff = 1.0 if mode == "O" else (1.0 - Y) * (1.0 - n_para2)
        # The ray gets close to its cutoff but does not cross it.
        assert np.max(X - cutoff) > -0.05
        np.testing.assert_array_less(X - cutoff, 2e-3)
        r_n_phi = position[:, 0] * n_vec[:, 1] - position[:, 1] * n_vec[:, 0]
        np.testing.assert_allclose(r_n_phi, r_n_phi[0], rtol=0, atol=1e-4)
    end_distance = np.linalg.norm(
        np.asarray(result.beam_profile.position[-1])
        - np.asarray(converged.beam_profile.position[-1])
    )
    assert end_distance < 1e-3


def test_x_mode_ray_turns_at_the_fold_and_reflects_between_the_folds(
    tokamak_magnetic_configuration,
):
    """An overdense X-mode ray at Y > 1 turns at the fold of the dispersion relation,
    reflects at X = 1 with N_perp = 0 and turns at the fold again on its way out.

    42 GHz, launched at 45 degrees to the major radius in the midplane. At the fold
    the two roots N_perp^2 at the ray's N_par meet at a finite N_perp, at
    X = 1 + Y^2 (1 - N_par^2)^2 / (4 N_par^2); between the two folds the ray runs on
    the other root down to N_perp = 0 at X = 1. The Appleton-Hartree Hamiltonian of
    #89 passes the fold and leaves the dispersion surface at that point (|N|^2 - 1
    of 0.07 to 0.4 back in vacuum, at any tolerance).
    """
    rho = jnp.linspace(0, 1, 80)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.67 * (1 - rho**2),
        electron_temperature=0.03 * jnp.ones_like(rho),
    )
    angle = np.deg2rad(45.0)
    beam = Beam(
        position=jnp.array([4.3, 0.0, 0.0]),
        direction=jnp.array([-np.cos(angle), np.sin(angle), 0.0]),
        frequency=42e9,
        mode="X",
        power=1e6,
    )
    converged = trace(
        tokamak_magnetic_configuration,
        profiles,
        beam,
        settings=TracerSettings(
            relative_tolerance=1e-7,
            absolute_tolerance=1e-9,
            max_step_size=0.004,
            max_steps=8192,
        ),
    ).trimmed()
    result = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()

    for traced, tolerance in ((result, 1e-3), (converged, 1e-5)):
        assert not traced.incomplete
        bp = traced.beam_profile
        # Back in vacuum the ray is on the dispersion surface |N| = 1.
        n_end = np.asarray(bp.refractive_index[-1])
        assert abs(n_end @ n_end - 1) < tolerance

    bp = converged.beam_profile
    x = (
        np.asarray(quantities.electron_plasma_frequency(bp.electron_density))
        / beam.frequency
    ) ** 2
    magnetic_field = np.asarray(bp.magnetic_field)
    b_norm = np.linalg.norm(magnetic_field, axis=1)
    y = np.asarray(quantities.electron_cyclotron_frequency(b_norm)) / beam.frequency
    n_vec = np.asarray(bp.refractive_index)
    n_par = np.sum(n_vec * magnetic_field, axis=1) / b_norm
    n_perp2 = np.sum(n_vec**2, axis=1) - n_par**2
    # The ray turns at the fold, at a finite N_perp ...
    i_fold = np.argmax(x)
    x_fold = 1 + y[i_fold] ** 2 * (1 - n_par[i_fold] ** 2) ** 2 / (
        4 * n_par[i_fold] ** 2
    )
    np.testing.assert_allclose(x[i_fold], x_fold, rtol=1e-4)
    assert n_perp2[i_fold] > 0.05
    # ... and reflects at X = 1, where N_perp vanishes.
    overdense = x > 0.99
    i_reflection = np.flatnonzero(overdense)[np.argmin(n_perp2[overdense])]
    assert n_perp2[i_reflection] < 1e-4
    np.testing.assert_allclose(x[i_reflection], 1.0, atol=1e-3)

    end_distance = np.linalg.norm(
        np.asarray(result.beam_profile.position[-1])
        - np.asarray(converged.beam_profile.position[-1])
    )
    assert end_distance < 1e-3


@pytest.mark.parametrize("theta", [0.02, 0.0154, 0.0177])
def test_optical_depth_gradient_matches_finite_differences(
    tokamak_magnetic_configuration, theta
):
    """jax.grad of tau with respect to the launch angle agrees with finite differences.

    The derivative of a trajectory needs second derivatives of the interpolated B and
    rho, which a piecewise linear interpolant lacks (it gives -1.1 at theta = 0.02
    instead of -2.1), and of the density profile. The tolerances are tight so that
    the finite differences are not dominated by changes of the step sequence.
    """
    rho = jnp.linspace(0, 1, 40)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.4 * (1 - rho**2) + 0.2,
        electron_temperature=3.0 * (1 - rho**2) + 0.1,
    )
    d0 = jnp.array([-1.0, 0.3, 0.2]) / jnp.linalg.norm(jnp.array([-1.0, 0.3, 0.2]))
    e = jnp.array([0.0, 0.0, 1.0]) - d0[2] * d0
    e = e / jnp.linalg.norm(e)
    settings = TracerSettings(
        relative_tolerance=1e-9,
        absolute_tolerance=1e-11,
        max_step_size=0.002,
        max_steps=32768,
    )

    def optical_depth(theta):
        beam = Beam(
            position=jnp.array([4.3, 0.0, 0.0]),
            direction=jnp.cos(theta) * d0 + jnp.sin(theta) * e,
            frequency=140e9,
            mode="O",
            power=1e6,
        )
        result = trace(
            tokamak_magnetic_configuration,
            profiles,
            beam,
            settings=settings,
        )
        tau = result.beam_profile.optical_depth
        return jnp.max(jnp.where(jnp.isfinite(tau), tau, 0.0))

    h = 1e-3
    gradient = jax.jit(jax.grad(optical_depth))(theta)
    tau = jax.jit(optical_depth)
    finite_difference = (tau(theta + h) - tau(theta - h)) / (2 * h)
    np.testing.assert_allclose(gradient, finite_difference, rtol=1e-3)


def test_optical_depth_gradient_at_absorbing_edge(tokamak_magnetic_configuration):
    """The fundamental resonance lies at the high-field edge of the profile."""
    rho = jnp.linspace(0, 1, 40)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.4 * (1 - rho**2) + 0.2,
        electron_temperature=3.0 * (1 - rho**2) + 0.1,
    )
    settings = TracerSettings(
        relative_tolerance=1e-9,
        absolute_tolerance=1e-11,
        max_step_size=0.002,
        max_steps=8192,
    )

    def optical_depth(radius, theta):
        beam = Beam(
            position=jnp.array([radius, 0.0, 0.0]),
            direction=jnp.array([jnp.cos(theta), 0.0, jnp.sin(theta)]),
            frequency=104.93e9,
            mode="O",
            power=1e6,
        )
        result = trace(
            tokamak_magnetic_configuration,
            profiles,
            beam,
            trim=False,
            settings=settings,
        )
        return result.optical_depth, result.incomplete

    evaluate = jax.jit(jax.value_and_grad(optical_depth, argnums=(0, 1), has_aux=True))
    # Translating a radial launch in vacuum leaves the path through the plasma
    # fixed, whether the ray meets the resonance on entry or on exit.
    for radius, angle in ((1.7, 0.0), (4.3, jnp.pi)):
        (tau, incomplete), (dr, _) = evaluate(radius, angle)
        assert not incomplete
        assert tau > 0.04
        assert abs(dr) < 0.5

    # A tilt moves the entry point. Use a difference large enough to resolve
    # the change in tau above the integration error at the discontinuity.
    theta, h = 0.08, 0.002
    (_, incomplete), (_, gradient) = evaluate(1.7, theta)
    (plus, plus_incomplete), _ = evaluate(1.7, theta + h)
    (minus, minus_incomplete), _ = evaluate(1.7, theta - h)
    assert not (incomplete or plus_incomplete or minus_incomplete)
    np.testing.assert_allclose(gradient, (plus - minus) / (2 * h), rtol=0.05)


def test_optical_depth_gradient_matches_finite_differences_on_w7x(
    w7x_magnetic_configuration,
):
    """jax.grad of tau agrees with finite differences on W7-X.

    The differentiated function returns the flag of an incomplete trace as well.
    """
    rho = jnp.linspace(0, 1, 200)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.3 * (1 - rho**2) + 0.2,
        electron_temperature=3.0 * (1 - rho**2) + 0.1,
    )
    position = jnp.array(w7x.PortA.D1.cartesian)
    d0 = jnp.array(w7x.w7x_aiming_angles_to_direction(-8.0, 12.0, w7x.PortA.D1.phi_deg))
    e = jnp.array([0.0, 0.0, 1.0]) - d0[2] * d0
    e = e / jnp.linalg.norm(e)
    settings = TracerSettings(
        relative_tolerance=1e-9,
        absolute_tolerance=1e-11,
        max_step_size=0.002,
        max_steps=32768,
    )

    def optical_depth(theta):
        beam = Beam(
            position=position,
            direction=jnp.cos(theta) * d0 + jnp.sin(theta) * e,
            frequency=140e9,
            mode="O",
            power=1e6,
        )
        result = trace(w7x_magnetic_configuration, profiles, beam, settings=settings)
        return result.optical_depth, result.incomplete

    theta, h = 0.02, 1e-3
    gradient, incomplete = jax.jit(jax.grad(optical_depth, has_aux=True))(theta)
    tau = jax.jit(lambda angle: optical_depth(angle)[0])
    finite_difference = (tau(theta + h) - tau(theta - h)) / (2 * h)
    assert not incomplete
    np.testing.assert_allclose(gradient, finite_difference, rtol=1e-3)


def _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration):
    """Shared setup for TracerSettings tests using the analytic tokamak fixture."""
    R0 = 3.0
    rho = jnp.linspace(0, 1, 40)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.5 * (1 - rho**2),
        electron_temperature=3.0 * (1 - rho**2),
    )
    beam = Beam(
        position=jnp.array([R0 + 1.3, 0.0, 0.0]),  # in vacuum, rho = 1.3
        direction=jnp.array([-1.0, 0.0, 0.0]),
        frequency=140e9,
        mode="O",
        power=1e6,
    )
    return beam, profiles


def test_launched_on_hamiltonian_flags_launches_off_the_dispersion_surface(
    tokamak_magnetic_configuration,
):
    """H is conserved along the ray, so a launch with H != 0 stays off the surface.

    In vacuum H = |N|^2 - 1, and the ray starts with the unit vector along
    Beam.direction, whatever its length. Inside the plasma the unit vector does not
    satisfy the dispersion relation, and trace warns.
    """
    in_vacuum, profiles = _make_tokamak_beam_and_profiles(
        tokamak_magnetic_configuration
    )
    inside = replace(in_vacuum, position=jnp.array([3.8, 0.0, 0.0]))  # rho = 0.8
    run = jax.jit(functools.partial(trace, settings=TracerSettings(max_arc_length=0.5)))

    def launched_on_hamiltonian(beam):
        return bool(
            run(tokamak_magnetic_configuration, profiles, beam).launched_on_hamiltonian
        )

    assert launched_on_hamiltonian(in_vacuum)
    assert launched_on_hamiltonian(
        replace(in_vacuum, direction=(1 + 1e-3) * in_vacuum.direction)
    )
    assert not launched_on_hamiltonian(inside)

    settings = TracerSettings(max_arc_length=0.5)
    with pytest.warns(RuntimeWarning, match="does not start in vacuum"):
        trace(
            tokamak_magnetic_configuration, profiles, inside, settings=settings
        ).trimmed()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*does not start in vacuum.*")
        with pytest.warns(RuntimeWarning, match="max_arc_length"):
            trace(
                tokamak_magnetic_configuration, profiles, in_vacuum, settings=settings
            ).trimmed()


def test_length_of_beam_direction_has_no_effect(tokamak_magnetic_configuration):
    """The ray starts with the unit vector along Beam.direction.

    A launch vector of another length would put the ray on H = |N|^2 - 1 != 0 for its
    whole path. With the scaling, the derivative with respect to the direction has no
    component along it.
    """
    _, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    unit = jnp.array([-1.0, 0.3, 0.2]) / jnp.linalg.norm(jnp.array([-1.0, 0.3, 0.2]))
    beam = Beam(
        position=jnp.array([4.3, 0.0, 0.0]),
        direction=unit,
        frequency=140e9,
        mode="O",
        power=1e6,
    )

    def run(direction):
        return trace(
            tokamak_magnetic_configuration,
            profiles,
            replace(beam, direction=direction),
        )

    def optical_depth(direction):
        tau = run(direction).beam_profile.optical_depth
        return jnp.max(jnp.where(jnp.isfinite(tau), tau, 0.0))

    # A factor of two is exact in floating point, so both launches start with the
    # same unit vector to the last bit. Any other factor changes it by rounding,
    # which moves the adaptive steps and the saved points with them.
    reference, scaled = jax.jit(run)(unit), jax.jit(run)(2.0 * unit)
    assert reference.launched_on_hamiltonian and scaled.launched_on_hamiltonian
    assert float(reference.optical_depth) > 1.0
    np.testing.assert_array_equal(scaled.optical_depth, reference.optical_depth)
    np.testing.assert_array_equal(
        scaled.beam_profile.position, reference.beam_profile.position
    )

    gradient = np.asarray(jax.jit(jax.grad(optical_depth))(unit))
    along = float(gradient @ np.asarray(unit))
    assert np.linalg.norm(gradient) > 1e-3
    assert abs(along) < 1e-8 * np.linalg.norm(gradient)


def test_tracer_settings_non_default_runs_under_jit(tokamak_magnetic_configuration):
    """Non-default TracerSettings are accepted by trace() and produce finite results.

    trace() calls trace_jitted internally, which is @jax.jit, so this exercises
    that all TracerSettings fields are valid JAX pytree leaves.
    """
    beam, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    settings = TracerSettings(
        relative_tolerance=1e-5,
        absolute_tolerance=1e-7,
        max_step_size=0.02,
        max_arc_length=15.0,
    )

    result = trace(
        tokamak_magnetic_configuration, profiles, beam, settings=settings
    ).trimmed()

    assert jnp.isfinite(result.absorbed_power)
    assert jnp.isfinite(result.optical_depth)


def test_step_limit_is_reported_instead_of_silently_truncating(
    tokamak_magnetic_configuration,
):
    """A trace that runs out of ODE steps is flagged instead of reporting ~0 power.

    The X-mode ray at the second harmonic is fully absorbed in about 100 steps.
    """
    _, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    beam = Beam(
        position=jnp.array([4.3, 0.0, 0.0]),
        direction=jnp.array([-1.0, 0.0, 0.0]),
        frequency=140e9,
        mode="X",
        power=1e6,
    )
    short = TracerSettings(max_steps=16)

    with pytest.warns(RuntimeWarning, match="max_steps=16"):
        truncated = trace(
            tokamak_magnetic_configuration, profiles, beam, settings=short
        ).trimmed()
    assert bool(truncated.incomplete)
    # The budget counts rejected steps as well, so at most 17 points are saved.
    assert truncated.beam_profile.arc_length.shape[0] <= 17

    # trace must stay traceable: the flag is a traced array, not a Python bool.
    padded = jax.jit(functools.partial(trace, settings=short))(
        tokamak_magnetic_configuration, profiles, beam
    )
    assert bool(padded.incomplete)

    complete = trace(
        tokamak_magnetic_configuration,
        profiles,
        beam,
        settings=TracerSettings(max_steps=128),
    ).trimmed()
    assert not bool(complete.incomplete)
    assert float(complete.absorbed_power_fraction) > 0.99
    # The ray stops where exp(-tau) reaches 1e-3, not at the end of the step past it.
    np.testing.assert_allclose(complete.optical_depth, np.log(1e3), rtol=1e-6)


def test_beam_profile_is_padded_and_trimmed_removes_the_padding(
    tokamak_magnetic_configuration,
):
    """trace pads beam_profile after the end of the ray; trimmed() removes it."""
    beam, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    padded = trace(tokamak_magnetic_configuration, profiles, beam)
    profile = padded.beam_profile
    valid = np.asarray(profile.valid)
    n = int(valid.sum())
    assert valid.shape == (TracerSettings().max_steps + 1,)
    assert 1 < n < valid.size
    assert np.all(valid[:n]) and not np.any(valid[n:])
    for name in (
        "position",
        "arc_length",
        "refractive_index",
        "optical_depth",
        "absorption_coefficient",
        "electron_density",
        "electron_temperature",
        "magnetic_field",
        "normalized_effective_radius",
    ):
        values = np.asarray(getattr(profile, name))
        assert np.all(np.isfinite(values[:n])), name
        assert np.all(np.isnan(values[n:])), name
    power_density = np.asarray(profile.linear_power_density)
    assert np.all(np.isfinite(power_density[:n]))
    assert np.all(power_density[n:] == 0.0)

    trimmed = padded.trimmed()
    assert trimmed.beam_profile.arc_length.shape == (n,)
    assert np.all(np.asarray(trimmed.beam_profile.valid))
    np.testing.assert_array_equal(
        trimmed.beam_profile.position, np.asarray(profile.position)[:n]
    )
    np.testing.assert_array_equal(trimmed.optical_depth, padded.optical_depth)
    np.testing.assert_allclose(
        trimmed.optical_depth, trimmed.beam_profile.optical_depth[-1], rtol=1e-12
    )


def test_gradient_of_a_loss_on_the_beam_profile_is_finite(
    tokamak_magnetic_configuration,
):
    """The padding does not leak NaN into the gradient once it is replaced.

    The plasma quantities along the ray are evaluated at the padded positions too;
    a NaN derivative there would reach the ODE adjoint even though the padded
    entries get a zero cotangent.
    """
    beam, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    d0 = jnp.array([-1.0, 0.0, 0.0])
    e = jnp.array([0.0, 0.0, 1.0])

    def loss(theta):
        direction = jnp.cos(theta) * d0 + jnp.sin(theta) * e
        profile = trace(
            tokamak_magnetic_configuration,
            profiles,
            replace(beam, direction=direction),
        ).beam_profile
        rho = jnp.where(profile.valid, profile.normalized_effective_radius, 0.0)
        weight = jnp.exp(-(((rho - 0.3) / 0.1) ** 2))
        return jnp.sum(profile.linear_power_density * weight)

    value, gradient = jax.jit(jax.value_and_grad(loss))(0.05)
    assert np.isfinite(value) and float(value) > 0
    assert np.isfinite(gradient) and float(gradient) != 0


def test_trace_vmaps_over_beams(tokamak_magnetic_configuration):
    """trace works under jax.vmap; trimmed() refuses a batched result."""
    beam, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    directions = jnp.array([[-1.0, 0.0, 0.0], [-1.0, 0.1, 0.05]])

    def run(direction):
        return trace(
            tokamak_magnetic_configuration,
            profiles,
            replace(beam, direction=direction),
        )

    batched = jax.vmap(run)(directions)
    assert batched.optical_depth.shape == (2,)
    for direction, tau in zip(directions, batched.optical_depth):
        np.testing.assert_allclose(tau, run(direction).optical_depth, rtol=1e-6)
    with pytest.raises(ValueError, match="single trace"):
        batched.trimmed()


def test_ray_stops_at_the_upper_hybrid_resonance(tokamak_magnetic_configuration):
    """An X-mode ray from the high-field side stops in front of the upper-hybrid layer.

    At 56 GHz the ray starts at Y = 2.2, crosses Y = 1 and approaches the layer
    1 - X - Y² = 0 near the low-field edge from the side where this is negative.
    There n_perp² grows as 1 / (X + Y² - 1); the ray ends where n_perp reaches
    TracerSettings.max_refractive_index_perp = 10. The
    temperature is 1 eV, so that the ray is not absorbed at Y = 1 on the way.
    """
    rho = jnp.linspace(0, 1, 101)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.02 + 0.18 * (1 - rho**2),
        electron_temperature=1e-3 * jnp.ones_like(rho),
    )
    angle = np.deg2rad(20.0)
    beam = Beam(
        position=jnp.array([1.7, 0.0, 0.0]),
        direction=jnp.array([np.cos(angle), np.sin(angle), 0.0]),
        frequency=56e9,
        mode="X",
        power=1e6,
    )

    with pytest.warns(RuntimeWarning, match="resonance"):
        result = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()

    assert bool(result.stopped_at_resonance)
    assert bool(result.incomplete)
    profile = result.beam_profile
    refractive_index = np.asarray(profile.refractive_index[-1])
    magnetic_field = np.asarray(profile.magnetic_field[-1])
    n_parallel = refractive_index @ magnetic_field / np.linalg.norm(magnetic_field)
    np.testing.assert_allclose(
        refractive_index @ refractive_index - n_parallel**2, 100.0, rtol=1e-4
    )
    x = (
        float(quantities.electron_plasma_frequency(profile.electron_density[-1])) / 56e9
    ) ** 2
    y = (
        float(quantities.electron_cyclotron_frequency(np.linalg.norm(magnetic_field)))
        / 56e9
    )
    assert -2e-3 < 1 - x - y**2 < 0
    # The power that arrives at the layer is not counted as absorbed.
    assert float(result.absorbed_power_fraction) < 1e-3

    # trace must stay traceable, and the default settings must already be
    # converged: the layer is approached with resolved steps.
    padded = jax.jit(trace)(tokamak_magnetic_configuration, profiles, beam)
    assert bool(padded.stopped_at_resonance)
    with pytest.warns(RuntimeWarning, match="resonance"):
        fine = trace(
            tokamak_magnetic_configuration,
            profiles,
            beam,
            settings=TracerSettings(
                relative_tolerance=1e-7,
                absolute_tolerance=1e-9,
                max_step_size=2e-3,
                max_steps=8192,
            ),
        ).trimmed()
    np.testing.assert_allclose(
        profile.position[-1], fine.beam_profile.position[-1], atol=1e-4
    )

    # The stop follows TracerSettings.max_refractive_index_perp.
    with pytest.warns(RuntimeWarning, match="max_refractive_index_perp"):
        earlier = trace(
            tokamak_magnetic_configuration,
            profiles,
            beam,
            settings=TracerSettings(max_refractive_index_perp=5.0),
        ).trimmed()
    n_end = np.asarray(earlier.beam_profile.refractive_index[-1])
    b_end = np.asarray(earlier.beam_profile.magnetic_field[-1])
    np.testing.assert_allclose(
        n_end @ n_end - (n_end @ b_end) ** 2 / (b_end @ b_end), 25.0, rtol=1e-4
    )
    assert float(earlier.beam_profile.arc_length[-1]) < float(profile.arc_length[-1])

    # The O mode crosses the same layer without a resonance.
    o_mode = trace(
        tokamak_magnetic_configuration, profiles, replace(beam, mode="O")
    ).trimmed()
    assert not bool(o_mode.stopped_at_resonance)
    assert not bool(o_mode.incomplete)


def test_ray_leaving_the_plasma_stops_at_the_exit_condition(w7x_wout):
    """A ray leaving the plasma with a long step stops exactly at rho = 1.05.

    The last step of this ray goes from rho = 1.04 to rho = 1.12, and rho is not
    monotonic along it, so the root find must stay inside the step.
    """
    # B scaled to 3 T on axis.
    configuration = MagneticConfiguration.from_vmec_wout(
        w7x_wout, magnetic_field_scale=1.1792
    )
    phi = np.deg2rad(352.876)
    beam = Beam(
        position=jnp.array([6.6192 * np.cos(phi), 6.6192 * np.sin(phi), 0.4963]),
        direction=jnp.array([-0.89116, 0.44952, -0.06135]),
        frequency=45.4e9,
        mode="X",
        power=1e6,
    )
    rho = np.linspace(0, 1, 45)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.1 * (1 - rho**2),
        electron_temperature=8.0 * (1 - rho**2),
    )

    result = trace(configuration, profiles, beam).trimmed()

    assert not bool(result.incomplete)
    assert np.all(np.diff(result.beam_profile.arc_length) > 0)
    np.testing.assert_allclose(
        result.beam_profile.normalized_effective_radius[-1], 1.05, rtol=1e-6
    )


def test_ray_leaving_the_plasma_beyond_the_field_grid_stops_at_the_exit_condition():
    """A ray whose last step ends outside the field grid still stops at rho = 1.05.

    The grid of this tokamak ends 0.1 mm beyond rho = 1.05 in the midplane, so the
    step that crosses rho = 1.05 ends where the field is zero.
    """
    major_radius, edge = 3.0, 1.0501
    r_grid = jnp.linspace(major_radius - edge, major_radius + edge, 60)
    z_grid = jnp.linspace(-edge, edge, 60)
    r_2d, z_2d = jnp.meshgrid(r_grid, z_grid, indexing="ij")
    zeros = jnp.zeros_like(r_2d)
    rho_1d = jnp.linspace(0, 1, 200)
    configuration = MagneticConfiguration(
        rphiz=jnp.stack(
            jnp.meshgrid(r_grid, jnp.array([0.0]), z_grid, indexing="ij"), axis=-1
        ),
        magnetic_field=jnp.stack([zeros, 2.5 * major_radius / r_2d, zeros], axis=-1)[
            :, jnp.newaxis
        ],
        rho=jnp.hypot(r_2d - major_radius, z_2d)[:, jnp.newaxis],
        nfp=1,
        is_stellarator_symmetric=False,
        rho_1d=rho_1d,
        dvolume_drho=4.0 * jnp.pi**2 * major_radius * rho_1d,
        is_axisymmetric=True,
    )
    beam = Beam(
        position=jnp.array([4.2, 0.0, 0.0]),
        direction=jnp.array([-1.0, 0.0, 0.0]),
        frequency=140e9,
        mode="O",
        power=1e6,
    )
    rho = np.linspace(0, 1, 45)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.3 * (1 - rho**2),
        electron_temperature=3.0 * (1 - rho**2),
    )

    result = trace(configuration, profiles, beam).trimmed()

    assert not bool(result.incomplete)
    np.testing.assert_allclose(
        result.beam_profile.normalized_effective_radius[-1], 1.05, rtol=1e-6
    )
    np.testing.assert_allclose(result.beam_profile.arc_length[-1], 2.25, atol=1e-3)


def test_tracer_settings_max_arc_length_limits_trajectory(
    tokamak_magnetic_configuration,
):
    """A short max_arc_length stops the ray at that length and flags it incomplete."""
    beam, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)

    result_default = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()
    with pytest.warns(RuntimeWarning, match="max_arc_length"):
        result_short = trace(
            tokamak_magnetic_configuration,
            profiles,
            beam,
            settings=TracerSettings(max_arc_length=0.5),
        ).trimmed()
    assert bool(result_short.incomplete)
    assert not bool(result_default.incomplete)

    default_length = float(result_default.beam_profile.arc_length[-1])
    short_length = float(result_short.beam_profile.arc_length[-1])
    assert short_length < default_length
    # The event root find ends the ray at the cap itself, not at the end of the
    # step that crossed it.
    np.testing.assert_allclose(short_length, 0.5, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("start_r", "direction_r"),
    [(4.2, -1.0), (4.2, 1.0), (4.55, -1.0)],
)
def test_arc_length_limit_before_plasma_entry(
    tokamak_magnetic_configuration, start_r, direction_r
):
    """The length cap can be reached while the entire ray is still in vacuum."""
    beam, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    beam = replace(
        beam,
        position=jnp.array([start_r, 0.0, 0.0]),
        direction=jnp.array([direction_r, 0.0, 0.0]),
    )
    settings = TracerSettings(max_arc_length=0.02, max_step_size=0.004, max_steps=48)
    with pytest.warns(RuntimeWarning) as emitted:
        result = trace(
            tokamak_magnetic_configuration, profiles, beam, settings=settings
        ).trimmed()

    np.testing.assert_allclose(result.beam_profile.arc_length[-1], 0.02, atol=1e-8)
    np.testing.assert_allclose(
        result.beam_profile.position[-1],
        [start_r + direction_r * 0.02, 0.0, 0.0],
        atol=1e-8,
    )
    assert result.incomplete
    assert result.absorbed_power == 0
    assert not result.stopped_at_resonance
    assert any("max_arc_length" in str(w.message) for w in emitted)


def test_ray_crossing_the_edge_layer_goes_on_to_the_plasma(
    tokamak_magnetic_configuration,
):
    """A ray is not stopped where it leaves the edge layer without having met plasma.

    It passes over the near cross-section of the torus at rho = 1.03 and descends into
    the cross-section on the far side, where the second harmonic absorbs it.
    """
    rho = jnp.linspace(0.0, 1.0, 101)
    profiles = RadialProfiles(rho, 0.3 * (1 - rho**2), 3.0 * (1 - rho**2))
    slope = 1 / 30
    beam = Beam(
        position=jnp.array([4.4, 0.0, 1.03 + 1.4 * slope]),
        direction=jnp.array([-1.0, 0.0, -slope]),
        frequency=140e9,
        mode="X",
        power=1e6,
    )

    result = trace(tokamak_magnetic_configuration, profiles, beam).trimmed()

    radius = np.asarray(result.beam_profile.normalized_effective_radius)
    x = np.asarray(result.beam_profile.position)[:, 0]
    assert x[-1] < 0
    assert 1.02 < radius[x > 0].min() < 1.05
    assert not result.incomplete
    assert result.absorbed_power_fraction > 0.9


def test_deposition_stats():
    """Mean and std are weighted by the deposited power and normalised by its sum."""
    rho = jnp.linspace(0.0, 1.0, 11)
    dvolume_drho = jnp.ones(11)
    edges = jnp.concatenate([rho[:1], 0.5 * (rho[:-1] + rho[1:]), rho[-1:]])
    dV = jnp.diff(edges)

    # All power in the bin at rho = 0.3: mean is 0.3, independent of the amount.
    for amount in (1e-6, 0.5):
        power_binned = jnp.zeros(11).at[3].set(amount / dV[3])
        mean, std = _deposition_stats(power_binned, rho, dvolume_drho)
        np.testing.assert_allclose(float(mean), 0.3, atol=1e-12)
        assert float(std) < 1e-6

    # Equal power at rho = 0.2 and 0.6.
    power_binned = jnp.zeros(11).at[2].set(0.1 / dV[2]).at[6].set(0.1 / dV[6])
    mean, std = _deposition_stats(power_binned, rho, dvolume_drho)
    np.testing.assert_allclose(float(mean), 0.4, atol=1e-12)
    np.testing.assert_allclose(float(std), 0.2, atol=1e-12)

    # No deposited power.
    mean, std = _deposition_stats(jnp.zeros(11), rho, dvolume_drho)
    assert np.isnan(float(mean)) and np.isnan(float(std))


def test_deposition_stats_with_power_at_axis():
    """Power deposited in the axis bin, where dV/drho = 0, enters the statistics."""
    rho_grid = jnp.linspace(0.0, 1.0, 11)
    dvolume_drho = 2.0 * rho_grid  # dV/drho vanishes on the axis

    # Ray segment passing through the axis: 0.15 -> 0.0 -> 0.15.
    rho_trajectory = jnp.array([0.15, 0.1, 0.05, 0.0, 0.05, 0.1, 0.15])
    optical_depth = jnp.linspace(0.0, 1.0, 7)
    arc_length = jnp.linspace(0.0, 0.3, 7)
    power_binned = _bin_power_deposition(
        rho_grid, dvolume_drho, arc_length, rho_trajectory, optical_depth
    )
    mean, std = _deposition_stats(power_binned, rho_grid, dvolume_drho)
    assert np.isfinite(float(mean)) and np.isfinite(float(std))
    # Uniform deposition in rho on [0, 0.15]; bins centred at 0, 0.1 (0.05 width each
    # on [0, 0.05] and [0.05, 0.15]) give the mean (0.05 * 0 + 0.1 * 0.1) / 0.15.
    np.testing.assert_allclose(float(mean), 0.1 * 0.1 / 0.15, rtol=0.05)

    # All power in the axis bin.
    power_axis = jnp.zeros(11).at[0].set(0.5 / 1e-30)
    mean, _ = _deposition_stats(power_axis, rho_grid, dvolume_drho)
    np.testing.assert_allclose(float(mean), 0.0, atol=1e-12)


def test_bin_volumes_add_up_to_the_vmec_volume(w7x_wout):
    """The radial bins hold the plasma volume, and the axis bin is not empty."""
    rho_grid = jnp.linspace(0.0, 1.0, 200)
    volumes = _bin_volumes(rho_grid, dvolume_drho(w7x_wout, rho_grid))
    np.testing.assert_allclose(volumes.sum(), w7x_wout.volume_p, rtol=1e-4)
    # dV/drho ∝ rho near the axis, so the axis bin [0, Δ/2] holds 1/8 of the next.
    np.testing.assert_allclose(volumes[0] / volumes[1], 1 / 8, rtol=1e-2)


def test_bin_power_deposition():
    """Test the _bin_power_deposition helper function."""
    rho_grid = jnp.linspace(0.0, 1.0, 11)  # 11 points: 0.0, 0.1, ..., 1.0
    dvolume_drho = jnp.linspace(1.0, 2.0, 11)

    # Non-monotonic trajectory: enters at rho=0.9, reaches rho=0.3, exits to rho=0.8.
    # Crosses rho≈0.5 twice.
    rho_trajectory = jnp.array([0.9, 0.7, 0.5, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    optical_depth = jnp.linspace(0.0, 2.0, 9)  # tau: 0 → 2 along trajectory
    arc_length = jnp.linspace(0.0, 1.0, 9)

    result = _bin_power_deposition(
        rho_grid, dvolume_drho, arc_length, rho_trajectory, optical_depth
    )

    assert result.shape == rho_grid.shape
    assert jnp.all(jnp.isfinite(result))
    assert result[5] > 0  # rho=0.5 bin should have deposited power

    # Power conservation: sum(dP/dV * dV) = exp(-tau[0]) - exp(-tau[-1])
    edges = jnp.concatenate(
        [rho_grid[:1], 0.5 * (rho_grid[:-1] + rho_grid[1:]), rho_grid[-1:]]
    )
    total_deposited = jnp.sum(result * dvolume_drho * jnp.diff(edges))
    expected_total = float(jnp.exp(-optical_depth[0]) - jnp.exp(-optical_depth[-1]))
    np.testing.assert_allclose(total_deposited, expected_total, rtol=1e-5)


def test_bin_power_deposition_power_conservation():
    """Total deposited power equals exp(-tau_0) - exp(-tau_final) exactly."""
    rho_grid = jnp.linspace(0.0, 1.0, 200)
    dvolume_drho = jnp.ones(200)

    # Monotone trajectory: enters at rho=0.9, exits at rho=0.1
    rho_trajectory = jnp.linspace(0.9, 0.1, 20)
    optical_depth = jnp.linspace(0.0, 3.0, 20)  # tau_final = 3
    arc_length = jnp.linspace(0.0, 1.0, 20)

    result = _bin_power_deposition(
        rho_grid, dvolume_drho, arc_length, rho_trajectory, optical_depth
    )

    assert result.shape == rho_grid.shape

    traversed = (rho_grid >= 0.1) & (rho_grid <= 0.9)
    assert jnp.all(result[traversed] > 0), (
        "Bins along trajectory path should be populated"
    )

    edges = jnp.concatenate(
        [rho_grid[:1], 0.5 * (rho_grid[:-1] + rho_grid[1:]), rho_grid[-1:]]
    )
    total_deposited = jnp.sum(result * dvolume_drho * jnp.diff(edges))
    expected_total = 1.0 - float(jnp.exp(-optical_depth[-1]))  # 1 - exp(-3)
    np.testing.assert_allclose(total_deposited, expected_total, rtol=1e-5)


@pytest.mark.parametrize("ulps", [0, 1, 2, 3])
def test_bin_power_deposition_conserves_power_along_a_flux_surface(ulps):
    """A ray that stays on a flux surface up to rounding deposits what it loses.

    All of the absorption lies between two samples whose radii differ by one
    rounding step.
    """
    rho_grid = jnp.linspace(0.0, 1.0, 65)
    dvolume_drho = rho_grid
    after = np.arange(_N_INTERP) > _N_INTERP // 2
    radius = 33 / 64 / 64
    rho_trajectory = radius + (ulps + after) * np.spacing(radius)
    optical_depth = np.where(after, 3.0, 0.0)

    result = _bin_power_deposition(
        rho_grid,
        dvolume_drho,
        jnp.linspace(0.0, 1.0, _N_INTERP),
        jnp.asarray(rho_trajectory),
        jnp.asarray(optical_depth),
    )

    total_deposited = jnp.sum(result * _bin_volumes(rho_grid, dvolume_drho))
    np.testing.assert_allclose(total_deposited, 1 - np.exp(-3.0), rtol=1e-12)


@pytest.mark.parametrize("trim", [True, False], ids=["trimmed", "padded"])
def test_optically_thin_absorbed_power(tokamak_magnetic_configuration, trim):
    """A small positive optical depth gives a nonzero absorbed and deposited power."""
    config = tokamak_magnetic_configuration
    rho = jnp.linspace(0, 1, 101)
    profiles = RadialProfiles(rho, 1e-18 * (1 - rho**2), 3 * (1 - rho**2))
    beam = Beam(
        position=jnp.array([4.02, 0.0, 0.0]),
        direction=jnp.array([-1.0, 0.13, 0.0]),
        frequency=140e9,
        mode="O",
        power=1e6,
    )
    result = trace(config, profiles, beam, settings=TracerSettings(max_steps=384))
    if trim:
        result = result.trimmed()
    tau = float(result.optical_depth)
    assert 0 < tau < np.finfo(float).eps / 2
    expected = -np.expm1(-tau)
    np.testing.assert_allclose(
        result.absorbed_power_fraction, expected, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        result.absorbed_power, beam.power * expected, rtol=1e-12, atol=0
    )
    rho_bins = np.asarray(result.radial_profile.rho)
    edges = np.r_[0.0, (rho_bins[1:] + rho_bins[:-1]) / 2, 1.0]
    volumes = 6 * np.pi**2 * np.diff(edges**2)  # circular tokamak, R0=3, a=1
    binned = np.dot(volumes, result.radial_profile.volumetric_power_density)
    np.testing.assert_allclose(binned, beam.power * expected, rtol=1e-10, atol=0)


def test_bin_power_with_padded_zeros():
    """Padded entries (optical_depth=inf after trajectory end) contribute zero power."""
    rho_grid = jnp.linspace(0.0, 1.0, 11)
    dvolume_drho = jnp.ones(11)

    # 5 valid points followed by 5 inf-padded slots (diffrax fills unused slots with inf)
    rho_valid = jnp.array([0.8, 0.6, 0.4, 0.3, 0.5])
    tau_valid = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0])
    s_valid = jnp.linspace(0.0, 1.0, 5)
    rho_padded = jnp.zeros(5)
    tau_padded = jnp.full(5, jnp.inf)  # diffrax fills unused sol.ys slots with inf
    s_padded = jnp.full(5, jnp.inf)

    rho_trajectory = jnp.concatenate([rho_valid, rho_padded])
    optical_depth = jnp.concatenate([tau_valid, tau_padded])
    arc_length = jnp.concatenate([s_valid, s_padded])

    result_padded = _bin_power_deposition(
        rho_grid, dvolume_drho, arc_length, rho_trajectory, optical_depth
    )
    result_trimmed = _bin_power_deposition(
        rho_grid, dvolume_drho, s_valid, rho_valid, tau_valid
    )

    assert result_padded.shape == rho_grid.shape
    assert jnp.all(jnp.isfinite(result_padded))
    # Padded inf entries must not significantly change the result.
    # A global cubic spline has different boundary conditions when padded
    # points are present, so perfect agreement is not achievable; 5% is fine.
    np.testing.assert_allclose(result_padded, result_trimmed, rtol=0.05)


def test_bin_power_full_padded_arrays_match_trimmed():
    """inf-padded tail in all three arrays does not change the deposited power.

    This covers the sanitization path in _bin_power_deposition. diffrax fills
    arc_length, ode_state (→ optical_depth), and normalized_effective_radius with
    inf for every unused slot.
    """
    rho_grid = jnp.linspace(0.0, 1.0, 20)
    dvolume_drho = jnp.ones(20)

    n_valid = 8
    n_pad = 42  # simulate a large fixed-size buffer with many unused slots

    rho_valid = jnp.linspace(0.9, 0.2, n_valid)
    tau_valid = jnp.linspace(0.0, 2.5, n_valid)
    s_valid = jnp.linspace(0.0, 0.7, n_valid)

    # All three arrays are inf in the padded region — exactly as diffrax produces.
    rho_trajectory = jnp.concatenate([rho_valid, jnp.full(n_pad, jnp.inf)])
    optical_depth = jnp.concatenate([tau_valid, jnp.full(n_pad, jnp.inf)])
    arc_length = jnp.concatenate([s_valid, jnp.full(n_pad, jnp.inf)])

    result_full = _bin_power_deposition(
        rho_grid, dvolume_drho, arc_length, rho_trajectory, optical_depth
    )
    result_trimmed = _bin_power_deposition(
        rho_grid, dvolume_drho, s_valid, rho_valid, tau_valid
    )

    assert result_full.shape == rho_grid.shape
    assert jnp.all(jnp.isfinite(result_full)), (
        "inf in rho_trajectory (padded slots) must be sanitized before binning"
    )

    # Power conservation: total deposited power is the same regardless of padding.
    edges = jnp.concatenate(
        [rho_grid[:1], 0.5 * (rho_grid[:-1] + rho_grid[1:]), rho_grid[-1:]]
    )
    dV = dvolume_drho * jnp.diff(edges)
    total_full = float(jnp.sum(result_full * dV))
    total_trimmed = float(jnp.sum(result_trimmed * dV))
    np.testing.assert_allclose(total_full, total_trimmed, rtol=0.02)


def test_bin_power_deposition_single_point_returns_zeros():
    """n_valid=1 (s_max=0) returns an all-zero deposition profile without crashing.

    When the ODE solver terminates immediately (e.g., beam starts outside the
    plasma), arc_length = [0.0] and s_max = 0.  The padding formula
    s_max*(2+arange) would collapse all padded knots to 0, producing duplicate
    spline knots and corrupting the interpolation.  _bin_power_deposition must
    detect s_max==0 and return zeros instead of attempting the spline.
    """
    rho_grid = jnp.linspace(0.0, 1.0, 20)
    dvolume_drho = jnp.ones(20)

    # Single valid point (what diffrax produces for an immediately-terminated trace)
    # followed by inf padding.
    arc_length = jnp.array([0.0, jnp.inf, jnp.inf, jnp.inf])
    rho_trajectory = jnp.array([0.5, jnp.inf, jnp.inf, jnp.inf])
    optical_depth = jnp.array([0.0, jnp.inf, jnp.inf, jnp.inf])

    result = _bin_power_deposition(
        rho_grid, dvolume_drho, arc_length, rho_trajectory, optical_depth
    )

    assert result.shape == rho_grid.shape
    assert jnp.all(result == 0.0), "Single-point trace must return zero deposition"


def test_bin_power_long_padding_preserves_profile():
    """2047 padding slots after 2049 valid ones preserve total power and profile shape.

    Catches rho-padding bugs: using rho=0 for padding knots distorts the cubic
    spline's boundary derivative at s_max, creating artifacts near the trajectory end.
    """
    rho_grid = jnp.linspace(0.0, 1.0, 20)
    dvolume_drho = jnp.ones(20)

    n_valid = 2049
    n_bucket = 4096

    # Last rho is 0.45 (not 0), so zero-padding would distort the boundary derivative.
    rho_valid = jnp.linspace(0.9, 0.45, n_valid)
    tau_valid = jnp.linspace(0.0, 3.5, n_valid)
    s_valid = jnp.linspace(0.0, 2.5, n_valid)

    n_pad = n_bucket - n_valid  # 2047
    rho_buf = jnp.concatenate([rho_valid, jnp.full(n_pad, jnp.inf)])
    tau_buf = jnp.concatenate([tau_valid, jnp.full(n_pad, jnp.inf)])
    s_buf = jnp.concatenate([s_valid, jnp.full(n_pad, jnp.inf)])

    result_bucketed = _bin_power_deposition(
        rho_grid, dvolume_drho, s_buf, rho_buf, tau_buf
    )
    result_trimmed = _bin_power_deposition(
        rho_grid, dvolume_drho, s_valid, rho_valid, tau_valid
    )

    assert result_bucketed.shape == rho_grid.shape
    assert jnp.all(jnp.isfinite(result_bucketed))

    edges = jnp.concatenate(
        [rho_grid[:1], 0.5 * (rho_grid[:-1] + rho_grid[1:]), rho_grid[-1:]]
    )
    dV = dvolume_drho * jnp.diff(edges)
    total_bucketed = float(jnp.sum(result_bucketed * dV))
    total_trimmed = float(jnp.sum(result_trimmed * dV))

    # Total power and per-bin profile must match (latter catches spline boundary artifacts).
    np.testing.assert_allclose(total_bucketed, total_trimmed, rtol=0.01)
    np.testing.assert_allclose(result_bucketed, result_trimmed, rtol=0.05, atol=1e-6)


def test_x1_ray_absorbs_after_crossing_parallel_light_line(w7x_magnetic_configuration):
    """An X1 ray that crosses |N_parallel| = 1 is absorbed before a cold resonance.

    If absorption vanished at |N_parallel| = 1, the ray would approach divergent N
    and exhaust its step budget. The launch is step-2 validation sample 928 with
    the direction turned by 0.5 degrees toroidally and slightly raised, so that the
    ray crosses the light line. Scale the native W7-X field to approximately 2.5 T,
    as in the validation scan.
    """
    configuration = replace(
        w7x_magnetic_configuration,
        magnetic_field=w7x_magnetic_configuration.magnetic_field * 0.982442,
    )
    rho = jnp.linspace(0.0, 1.0, 501)
    profiles = RadialProfiles(
        rho=rho,
        electron_density=0.2529599084569189
        * (
            0.032558900989367645
            + (1 - 0.032558900989367645)
            * (1 - rho**3.8262163882617397) ** 3.0092203020039183
        ),
        electron_temperature=8.219955542614228
        * (
            0.02921659320420252
            + (1 - 0.02921659320420252)
            * (1 - rho**2.478202073624697) ** 3.1351784534530545
        ),
    )
    beam = Beam(
        position=jnp.array(
            [6.2912875965327215, 0.7658132158020339, 0.5523136511803072]
        ),
        direction=jnp.array(
            [-0.5845069717463676, 0.8075827025569029, -0.07849699682650256]
        ),
        frequency=62.951748777242386e9,
        mode="X",
        power=1e6,
    )
    result = trace(configuration, profiles, beam).trimmed()
    bp = result.beam_profile
    n_parallel = jnp.sum(
        bp.refractive_index * bp.magnetic_field, axis=1
    ) / jnp.linalg.norm(bp.magnetic_field, axis=1)
    assert jnp.any(jnp.abs(n_parallel) > 1)
    assert not result.incomplete
    assert len(bp.arc_length) < 200
    np.testing.assert_allclose(result.optical_depth, np.log(1000), atol=1e-5, rtol=0)
    np.testing.assert_allclose(bp.arc_length[-1], 1.250, atol=0.002, rtol=0)


def test_step_times_carry_no_derivative(tokamak_magnetic_configuration):
    """Only the end of the ray depends on the launch; the step times do not.

    The step times are chosen by the controller, so derivatives are those of the
    discrete solve on a fixed time grid and do not depend on the number of
    checkpoints of the reverse pass. The end time is set by the termination event
    and depends on the launch.
    """
    beam, profiles = _make_tokamak_beam_and_profiles(tokamak_magnetic_configuration)
    interpolators = Interpolators(
        magnetic_field=build_magnetic_field_interpolator(
            tokamak_magnetic_configuration
        ),
        rho=build_rho_interpolator(tokamak_magnetic_configuration),
        electron_density=build_electron_density_profile_interpolator(profiles),
        electron_temperature=build_electron_temperature_profile_interpolator(profiles),
        is_axisymmetric=True,
    )
    setting = RaySetting(frequency=beam.frequency, mode=beam.mode)
    settings = TracerSettings(max_steps=512)

    def step_times(theta):
        direction = jnp.array([-jnp.cos(theta), jnp.sin(theta), 0.0])
        return solver._solve(
            jnp.asarray(beam.position),
            direction,
            setting,
            interpolators,
            tokamak_magnetic_configuration.nfp,
            settings,
        ).ts

    theta = 0.3
    times = step_times(theta)
    n = int(jnp.sum(jnp.isfinite(times)))
    # Reverse mode, as jax.grad uses.
    derivative = jax.jit(jax.jacrev(step_times))(theta)
    assert n > 20
    np.testing.assert_array_equal(derivative[: n - 1], 0.0)
    assert derivative[n - 1] != 0.0
