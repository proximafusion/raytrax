"""Equilibria without stellarator symmetry.

A symmetric equilibrium rotated toroidally is an equilibrium with `lasym` whose
coefficients are known exactly, so the rotated beam has to deposit like the original.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from raytrax import Beam, RadialProfiles, trace
from raytrax.equilibrium.interpolate import MagneticConfiguration
from raytrax.examples import w7x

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
        )
        for configuration, turn in (
            (w7x_magnetic_configuration, np.eye(3)),
            (rotated_w7x_configuration, rotation),
        )
    ]

    np.testing.assert_allclose(
        results[1].absorbed_power_fraction,
        results[0].absorbed_power_fraction,
        rtol=0,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        results[1].deposition_rho_mean,
        results[0].deposition_rho_mean,
        rtol=0,
        atol=5e-3,
    )


def test_a_rotated_equilibrium_has_the_same_volume(
    w7x_magnetic_configuration, rotated_w7x_configuration
):
    np.testing.assert_allclose(
        rotated_w7x_configuration.dvolume_drho,
        w7x_magnetic_configuration.dvolume_drho,
        rtol=1e-6,
        atol=1e-9,
    )
