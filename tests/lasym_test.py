"""Equilibria without stellarator symmetry.

A symmetric equilibrium rotated toroidally is an equilibrium with `lasym` whose
coefficients are known exactly, so the rotated beam has to deposit like the original.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from raytrax import Beam, RadialProfiles, trace
from raytrax.equilibrium.interpolate import (
    CylindricalGridResolution,
    MagneticConfiguration,
    VmecGridResolution,
    build_magnetic_field_interpolator,
    build_rho_interpolator,
)
from raytrax.examples import w7x
from raytrax.tracer import solver
from raytrax.tracer.buffers import Interpolators
from tests import ray_paths

_ROTATION = 0.23
"""Toroidal angle in rad, more than half a period of W7-X away from a symmetry plane."""


def _rotated(wout, angle: float):
    """The equilibrium rotated by `angle` about the Z axis."""
    updates = {}
    for symmetric, other, xn, sign in (
        ("rmnc", "rmns", wout.xn, -1),
        ("zmns", "zmnc", wout.xn, 1),
        ("bsupumnc", "bsupumns", wout.xn_nyq, -1),
        ("bsupvmnc", "bsupvmns", wout.xn_nyq, -1),
    ):
        coefficients = np.asarray(getattr(wout, symmetric))
        n = np.asarray(xn)[:, None]
        updates[symmetric] = coefficients * np.cos(n * angle)
        updates[other] = sign * coefficients * np.sin(n * angle)
    return wout.model_copy(update=updates | {"lasym": True})


@pytest.fixture
def rotated_w7x_configuration(w7x_wout):
    return MagneticConfiguration.from_vmec_wout(_rotated(w7x_wout, _ROTATION))


@pytest.mark.parametrize("theta_tor_deg", [0.0, 15.0])
def test_a_rotated_equilibrium_deposits_like_the_original(
    w7x_magnetic_configuration, rotated_w7x_configuration, theta_tor_deg
):
    rho = np.linspace(0, 1, 45)
    profiles = RadialProfiles(
        rho=jnp.array(rho),
        electron_density=jnp.array(0.75 * (1 - rho**2)),
        electron_temperature=jnp.array(3.0 * (1 - rho**2)),
    )
    rotation = np.array(
        [
            [np.cos(_ROTATION), -np.sin(_ROTATION), 0.0],
            [np.sin(_ROTATION), np.cos(_ROTATION), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    position = np.array(w7x.PortA.D1.cartesian)
    direction = np.array(w7x.w7x_aiming_angles_to_direction(5.0, theta_tor_deg, 0.094))

    results = [
        trace(
            configuration,
            profiles,
            Beam(
                position=jnp.array(turn @ position),
                direction=jnp.array(turn @ direction),
                frequency=jnp.array(140e9),
                mode="X",
                power=1e6,
            ),
            ray_paths.FINE_STEPS,
        )
        for configuration, turn in (
            (w7x_magnetic_configuration, np.eye(3)),
            (rotated_w7x_configuration, rotation),
        )
    ]

    np.testing.assert_allclose(
        results[1].deposition_rho_mean,
        results[0].deposition_rho_mean,
        rtol=0,
        atol=2e-4,
    )
    differences = ray_paths.path_differences(results[1], results[0], rotation)
    bounds = {
        "length": 2e-4,  # m
        "position": 2e-5,  # m
        "B": 2e-4,  # T
        "rho": 1e-4,
        "optical_depth": 3e-2,  # steep where absorbed, out of a total of 7
    }
    for name, bound in bounds.items():
        assert differences[name] < bound, (name, differences[name])


def test_a_rotated_equilibrium_has_the_same_volume(
    w7x_magnetic_configuration, rotated_w7x_configuration
):
    np.testing.assert_allclose(
        rotated_w7x_configuration.dvolume_drho,
        w7x_magnetic_configuration.dvolume_drho,
        rtol=1e-12,
        atol=0,
    )


def test_the_lasym_path_reproduces_a_symmetric_equilibrium(w7x_wout):
    """Setting `lasym` with all other-parity coefficients zero changes neither B nor
    rho in the plasma. 50 planes on the half period and 98 on the whole one have the
    same spacing, so the nodes coincide."""
    configurations = [
        MagneticConfiguration.from_vmec_wout(
            equilibrium,
            grid=VmecGridResolution(cylindrical=CylindricalGridResolution(n_phi=n)),
        )
        for equilibrium, n in ((w7x_wout, 50), (_rotated(w7x_wout, 0.0), 98))
    ]
    rng = np.random.default_rng(0)
    r = rng.uniform(4.6, 6.3, 20000)
    phi = rng.uniform(-np.pi, np.pi, 20000)
    z = rng.uniform(-1.0, 1.0, 20000)
    position = jnp.array(np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1))

    symmetric, lasym = (_field_and_rho_at(c, position) for c in configurations)

    plasma = symmetric[1] < 1
    assert plasma.sum() > 1000
    np.testing.assert_allclose(lasym[1], symmetric[1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        lasym[0][plasma], symmetric[0][plasma], rtol=0, atol=1e-10
    )


def _field_and_rho_at(configuration: MagneticConfiguration, position: jax.Array):
    """Cartesian B and rho at Cartesian positions, as the tracer evaluates them."""
    interpolators = Interpolators(
        magnetic_field=build_magnetic_field_interpolator(configuration),
        rho=build_rho_interpolator(configuration),
        electron_density=None,
        electron_temperature=None,
        is_stellarator_symmetric=configuration.is_stellarator_symmetric,
    )
    field = jax.vmap(
        lambda x: solver._eval_magnetic_field(x, interpolators, configuration.nfp)
    )(position)
    rho = jax.vmap(lambda x: solver._eval_rho(x, interpolators, configuration.nfp))(
        position
    )
    return np.asarray(field), np.asarray(rho)
