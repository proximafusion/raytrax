import dataclasses

import diffrax
import interpax
import jax
import jax.numpy as jnp
import numpy as np

from raytrax.equilibrium.interpolate import (
    build_magnetic_field_interpolator,
    build_rho_interpolator,
)
from raytrax.tracer import ray, solver
from raytrax.tracer.buffers import Interpolators
from raytrax.types import TracerSettings

jax.config.update("jax_enable_x64", True)


def test_dispersion_controller_preserves_smooth_flow_gradient(monkeypatch):
    """An analytic conserved flow checks AD with the extra error term on and off."""
    monkeypatch.setattr(
        solver,
        "_hamiltonian_scale",
        lambda y, args, cutoffs=None: solver._HamiltonianScale(
            value=jnp.sum(y[:6] ** 2) - 1,
            frequency_scale=jnp.asarray(-2.0),
            velocity=jnp.array([y[3], 0.0, 0.0]),
            cyclotron_ratio=jnp.asarray(0.0),
            resonance_width=jnp.asarray(0.0),
            subcritical_region=jnp.asarray(-1, dtype=jnp.int32),
        ),
    )

    def rhs(t, y, args):
        # Harmonic oscillator: x^2 + p^2 is conserved; tau integrates x^2 and the
        # arc length |dx/dt|.
        return jnp.array([y[3], 0.0, 0.0, -y[0], 0.0, 0.0, y[0] ** 2, jnp.abs(y[3])])

    setting = ray.RaySetting(frequency=jnp.asarray(140e9), mode="O")

    def integral(theta, weight):
        controller = solver._DispersionAwareController(
            diffrax.PIDController(rtol=1e-7, atol=1e-9), weight, jnp.asarray(0.1)
        )
        y0 = jnp.array([jnp.cos(theta), 0.0, 0.0, jnp.sin(theta), 0.0, 0.0, 0.0, 0.0])
        result = diffrax.diffeqsolve(
            diffrax.ODETerm(rhs),
            diffrax.Bosh3(),
            t0=0.0,
            t1=0.5,
            dt0=0.1,
            y0=y0,
            args=(setting, None, 1, None),
            stepsize_controller=controller,
            max_steps=4096,
        )
        return result.ys[-1, 6]

    theta, end = 1.2, 0.5
    expected_value = end / 2 + (np.sin(2 * end - 2 * theta) + np.sin(2 * theta)) / 4
    expected_gradient = (np.cos(2 * theta) - np.cos(2 * end - 2 * theta)) / 2
    value_and_grad = jax.jit(jax.value_and_grad(integral))
    for weight in (0.0, 30.0):
        value, gradient = value_and_grad(theta, jnp.asarray(weight))
        np.testing.assert_allclose(value, expected_value, rtol=2e-6)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-6)


def test_resonance_step_limit_retry_is_shorter(monkeypatch):
    """A step just above the resonance limit is retried on a clearly shorter interval.

    The detuning changes linearly along this step, so a retry shortened by exactly
    the ratio would land on the limit, and at t0 much larger than the step the end
    time t0 + dt / (1 + 1e-15) rounds back to t1.
    """
    slope, dt, t0 = 0.02, 1.0, 100.0
    # Twice the cyclotron ratio goes from 0.98 to 1.02 across the second harmonic,
    # a change of 0.04 against an allowed half width of 0.04 / (1 + 1e-15).
    width = 4 * slope * dt / (1 + 1e-15)
    monkeypatch.setattr(
        solver,
        "_hamiltonian_scale",
        lambda y, args, cutoffs=None: solver._HamiltonianScale(
            value=jnp.asarray(0.0),
            frequency_scale=jnp.asarray(-1.0),
            velocity=jnp.array([1.0, 0.0, 0.0]),
            cyclotron_ratio=0.49 + slope * y[0],
            resonance_width=jnp.asarray(width),
            subcritical_region=jnp.asarray(-1, dtype=jnp.int32),
        ),
    )
    controller = solver._DispersionAwareController(
        diffrax.PIDController(rtol=1e-6, atol=1e-8), jnp.asarray(0.0), jnp.asarray(10.0)
    )
    args = (ray.RaySetting(frequency=jnp.asarray(140e9), mode="O"), None, 1, None)
    y0 = jnp.zeros(8)
    y1 = y0.at[0].set(dt).at[7].set(dt)
    term = diffrax.ODETerm(lambda t, y, args: jnp.zeros(8))
    _, controller_state = controller.init(term, t0, t0 + dt, y0, dt, args, None, 3)
    keep_step, t0_next, t1_next, *_ = controller.adapt_step_size(
        t0, t0 + dt, y0, y1, args, jnp.zeros(8), 3, controller_state
    )
    assert not keep_step
    assert t0_next == t0
    assert t1_next - t0 < 0.95 * dt


def _mock_interpolators():
    """Create mock interpolators for testing."""
    # Magnetic field: constant 10 T in R direction (cylindrical coords → Cartesian)
    magnetic_field_interpolator = interpax.Interpolator3D(
        x=jnp.array([0.0, 10.0]),  # r
        y=jnp.array([0.0, 1.0]),  # phi
        z=jnp.array([0.0, 1.0]),  # z
        f=jnp.array(
            [
                [
                    [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                    [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                ],
                [
                    [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                    [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                ],
            ]
        ),
        method="linear",
    )

    # Rho: constant 0.5
    rho_interpolator = interpax.Interpolator3D(
        x=jnp.array([0.0, 10.0]),
        y=jnp.array([0.0, 1.0]),
        z=jnp.array([0.0, 1.0]),
        f=jnp.array([[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]),
        method="linear",
    )

    # Electron density profile: zero everywhere so the vacuum Hamiltonian
    # (ne = 0) is used, avoiding NaN in the warm-plasma gradient at the
    # mock's unphysical initial refractive index N=(1,1,1)/√3.
    electron_density_interpolator = interpax.Interpolator1D(
        x=jnp.array([0.0, 1.0]),
        f=jnp.array([0.0, 0.0]),
        method="linear",
    )

    # Electron temperature profile
    electron_temperature_interpolator = interpax.Interpolator1D(
        x=jnp.array([0.0, 1.0]),
        f=jnp.array([1.0, 1.0]),
        method="linear",
    )

    return Interpolators(
        magnetic_field=magnetic_field_interpolator,
        rho=rho_interpolator,
        electron_density=electron_density_interpolator,
        electron_temperature=electron_temperature_interpolator,
    )


def test_frequency_scale_is_the_derivative_of_h_at_fixed_wave_vector():
    r"""$\omega\,\partial H/\partial\omega$ at fixed $\boldsymbol{k}$, the scale of the
    frequency mismatch in the step control.

    In vacuum $H = |\boldsymbol{N}|^2 - 1$ with $\boldsymbol{N} = c\boldsymbol{k}/\omega$,
    so $\omega\,\partial H/\partial\omega = -2|\boldsymbol{N}|^2$. In a plasma it is
    compared with a central difference of $H$ at fixed $\boldsymbol{k}$.
    """
    setting = ray.RaySetting(frequency=jnp.array(238e9), mode="O")
    vacuum = _mock_interpolators()
    plasma = dataclasses.replace(
        vacuum,
        electron_density=interpax.Interpolator1D(
            x=jnp.array([0.0, 1.0]), f=jnp.array([0.3, 0.3]), method="linear"
        ),
    )
    y = jnp.array([1.0, 0.0, 0.0, 0.3, 0.5, 0.6, 0.0])
    n2 = float(jnp.sum(y[3:6] ** 2))

    scale = solver._hamiltonian_scale(y, (setting, vacuum, 5, None))
    np.testing.assert_allclose(scale.value, n2 - 1, rtol=1e-12)
    np.testing.assert_allclose(scale.frequency_scale, -2 * n2, rtol=1e-12)

    def h_at_fixed_k(frequency):
        shifted = ray.RaySetting(frequency=frequency, mode="O")
        y_shifted = y.at[3:6].set(y[3:6] * setting.frequency / frequency)
        return solver._hamiltonian_scale(y_shifted, (shifted, plasma, 5, None)).value

    step = 1e-5 * setting.frequency
    expected = (
        setting.frequency
        * (
            h_at_fixed_k(setting.frequency + step)
            - h_at_fixed_k(setting.frequency - step)
        )
        / (2 * step)
    )
    scale = solver._hamiltonian_scale(y, (setting, plasma, 5, None))
    np.testing.assert_allclose(scale.frequency_scale, expected, rtol=1e-7)


def test_termination_margin_is_finite_where_the_field_vanishes():
    """Outside the field grid B is zero; the margin there is that of the plasma edge."""
    no_field = dataclasses.replace(
        _mock_interpolators(),
        magnetic_field=interpax.Interpolator3D(
            x=jnp.array([0.0, 10.0]),
            y=jnp.array([0.0, 1.0]),
            z=jnp.array([0.0, 1.0]),
            f=jnp.zeros((2, 2, 2, 3)),
            method="linear",
        ),
    )
    setting = ray.RaySetting(frequency=jnp.array(238e9), mode="O")
    y = jnp.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1])

    margin = solver._cond_terminate(0.0, y, (setting, no_field, 5, TracerSettings()))

    # The mock has rho = 0.5 everywhere.
    np.testing.assert_allclose(margin, 1.05 - 0.5)


def test_ray_tracing():
    setting = ray.RaySetting(
        frequency=jnp.array(238e9),
        mode="X",
    )
    interpolators = _mock_interpolators()

    position = jnp.array([1.0, 0.0, 0.0])
    direction = jnp.array([1.0, 1.0, 1.0]) / jnp.sqrt(3.0)

    result, n_valid = solver.trace_jitted(
        position,
        direction,
        setting,
        interpolators,
        5,
    )

    assert n_valid.item() > 0
    assert result.ode_state.shape[1] == 8


def test_exit_margin_applies_once_the_ray_has_met_plasma():
    """A ray that has met no plasma cannot leave it: its margin is negative."""
    setting = ray.RaySetting(frequency=jnp.array(238e9), mode="O")
    args = (setting, _mock_interpolators(), 5, TracerSettings())
    y = jnp.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    assert solver._cond_terminate(0.0, y, args) < 0
    # The mock has rho = 0.5 everywhere.
    np.testing.assert_allclose(
        solver._cond_terminate(0.0, y.at[8].set(0.1), args), 1.05 - 0.5
    )


def _grid_interpolators(config):
    return dataclasses.replace(
        _mock_interpolators(),
        magnetic_field=build_magnetic_field_interpolator(config),
        rho=build_rho_interpolator(config),
    )


def test_diagnostic_gradient_ignores_padding(w7x_magnetic_configuration):
    """A field sample is linear in the scale even when followed by inf padding."""
    config = w7x_magnetic_configuration
    ys = jnp.zeros((5, 8)).at[0, 0].set(5.95).at[1:].set(jnp.inf)

    def b_phi(scale):
        c = dataclasses.replace(config, magnetic_field=scale * config.magnetic_field)
        diag = solver._compute_beam_diagnostics(ys, _grid_interpolators(c), c.nfp)
        return diag.magnetic_field[0, 1]

    value, derivative = jax.value_and_grad(b_phi)(1.0)
    assert abs(value) > 1.0
    np.testing.assert_allclose(derivative, value, rtol=1e-12)


def test_diagnostic_vjp_shares_the_equilibrium_grid(w7x_magnetic_configuration):
    """The reverse pass must not save a whole grid per point of the ray."""
    config = w7x_magnetic_configuration
    n = TracerSettings().max_steps + 1

    @jax.jit
    def diagnostics(field, rho, ys):
        c = dataclasses.replace(config, magnetic_field=field, rho=rho)
        return solver._compute_beam_diagnostics(ys, _grid_interpolators(c), c.nfp)

    # Inspect shapes only. Materialising the old pullback would take over 50 GiB.
    def pullback(field, rho, ys):
        return jax.vjp(diagnostics, field, rho, ys)[1]

    saved = jax.eval_shape(
        pullback, config.magnetic_field, config.rho, jax.ShapeDtypeStruct((n, 8), float)
    )
    assert all(a.size < n * config.rho.size for a in jax.tree.leaves(saved))


def test_quantities_computed_during_solve():
    """Test that diagnostics are computed correctly in post-processing."""
    setting = ray.RaySetting(
        frequency=jnp.array(238e9),
        mode="X",
    )
    interpolators = _mock_interpolators()

    position = jnp.array([1.0, 0.0, 0.0])
    direction = jnp.array([1.0, 1.0, 1.0]) / jnp.sqrt(3.0)

    result, n_valid = solver.trace_jitted(
        position,
        direction,
        setting,
        interpolators,
        5,
    )

    assert n_valid.item() > 0

    # Check first valid point has expected values from mock interpolators.
    # index 0 corresponds to the first saved arc-length point near s=0,
    # where the mock gives: B_R = 10 T at phi=0 → B_cart = [10, 0, 0];
    # rho = 0.5; ne = 0; Te = 1 keV.
    assert jnp.allclose(result.magnetic_field[0], jnp.array([10.0, 0.0, 0.0]), atol=0.1)
    assert jnp.allclose(result.electron_density[0], jnp.array(0.0), atol=1e-4)
    assert jnp.allclose(result.electron_temperature[0], jnp.array(1.0), atol=1e-4)
    assert jnp.allclose(
        result.normalized_effective_radius[0], jnp.array(0.5), atol=1e-4
    )
