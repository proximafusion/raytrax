"""Import of axisymmetric equilibria from OMAS data structures.

The data structures are nested dicts and lists, the layout of an OMAS JSON file, so
the tests run without OMAS.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from raytrax import Beam, RadialProfiles, trace
from raytrax.equilibrium.interpolate import (
    CylindricalGridResolution,
    MagneticConfiguration,
)


def _ods(r, z, psi, psi_1d, rho_tor_norm, outline, **fields):
    """An equilibrium IDS with one time slice; ``fields`` go into ``profiles_2d``.

    The keys ``ip``, ``f`` and ``volume`` go to ``global_quantities`` and
    ``profiles_1d`` instead.
    """
    ip = fields.pop("ip", 1e6)
    f = fields.pop("f", None)
    volume = fields.pop("volume", 10.0 * np.asarray(rho_tor_norm) ** 2)
    profiles_1d = {"psi": psi_1d, "rho_tor_norm": rho_tor_norm, "volume": volume}
    if f is not None:
        profiles_1d["f"] = f
    profiles_2d = {
        "grid_type": {"index": 1},
        "grid": {"dim1": r, "dim2": z},
        "psi": psi,
        **fields,
    }
    time_slice = {
        "profiles_2d": [profiles_2d],
        "profiles_1d": profiles_1d,
        "global_quantities": {"ip": ip},
        "boundary": {"outline": {"r": outline[0], "z": outline[1]}},
    }
    return {"equilibrium": {"time_slice": [time_slice]}}


# Circular tokamak of the tokamak_magnetic_configuration fixture.
R0, A, B0 = 3.0, 1.0, 2.5


def _circular_ods():
    r = np.linspace(R0 - 1.5 * A, R0 + 1.5 * A, 50)
    z = np.linspace(-1.5 * A, 1.5 * A, 60)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    psi_axis, psi_boundary = -1.0, 0.5
    psi = psi_axis + (psi_boundary - psi_axis) * ((rr - R0) ** 2 + zz**2) / A**2
    psi_n = np.linspace(0.0, 1.0, 101)
    angle = np.linspace(0.0, 2.0 * np.pi, 3600)
    return _ods(
        r,
        z,
        psi,
        psi_axis + (psi_boundary - psi_axis) * psi_n,
        np.sqrt(psi_n),
        (R0 + A * np.cos(angle), A * np.sin(angle)),
        b_field_r=np.zeros_like(rr),
        b_field_z=np.zeros_like(rr),
        b_field_tor=B0 * R0 / rr,
        volume=2.0 * np.pi**2 * R0 * A**2 * psi_n,
    )


def test_import_reproduces_the_analytic_tokamak(tokamak_magnetic_configuration):
    """The circular tokamak imported from OMAS is the fixture, and traces the same.

    Inside the boundary rho is sqrt(psi_n), as in the fixture; beyond it rho
    continues linearly in psi_n with the slope 1/2 of sqrt(psi_n) at the boundary.
    """
    fixture = tokamak_magnetic_configuration
    imported = MagneticConfiguration.from_omas(
        _circular_ods(), grid=CylindricalGridResolution(n_r=50, n_z=60)
    )
    assert imported.is_axisymmetric
    np.testing.assert_allclose(imported.rphiz, fixture.rphiz, atol=1e-12)
    np.testing.assert_allclose(
        imported.magnetic_field, fixture.magnetic_field, rtol=1e-12, atol=1e-12
    )
    rho = np.asarray(fixture.rho)
    np.testing.assert_allclose(
        imported.rho, np.where(rho <= 1.0, rho, (1.0 + rho**2) / 2.0), atol=1e-12
    )
    np.testing.assert_allclose(
        imported.dvolume_drho, fixture.dvolume_drho, rtol=1e-12, atol=1e-12
    )

    rho_profile = jnp.linspace(0, 1, 40)
    profiles = RadialProfiles(
        rho=rho_profile,
        electron_density=0.5 * (1 - rho_profile**2),
        electron_temperature=3.0 * (1 - rho_profile**2),
    )
    beam = Beam(
        position=jnp.array([R0 + 1.3, 0.0, 0.2]),
        direction=jnp.array([-1.0, 0.15, -0.1]),
        frequency=140e9,
        mode="X",
        power=1e6,
    )
    expected = trace(fixture, profiles, beam)
    result = trace(imported, profiles, beam)
    assert not result.incomplete
    # rho differs beyond the boundary, which the interpolant reads in the outermost
    # cells inside it.
    np.testing.assert_allclose(result.optical_depth, expected.optical_depth, rtol=1e-4)
    np.testing.assert_allclose(
        result.deposition_rho_mean, expected.deposition_rho_mean, atol=1e-4
    )


# Lower single null: psi_n = (x^2 + y^2 + y^3 / 3c) / (4 c^2 / 3) with x = R - R_AXIS and
# y = Z - Z_AXIS has its minimum on the axis and a saddle, the X-point, at y = -2c,
# where psi_n = 1. The private flux region below it has psi_n < 1 as well.
R_AXIS, Z_AXIS, C = 1.7, 0.1, 0.5
F0 = 3.4  # R B_phi
PSI_AXIS, PSI_BOUNDARY = -0.8, 0.2


def _normalized_flux(rr, zz):
    x, y = rr - R_AXIS, zz - Z_AXIS
    return (x**2 + y**2 + y**3 / (3.0 * C)) / (4.0 * C**2 / 3.0)


def _poloidal_field(rr, zz):
    """(B_R, B_Z) in COCOS 11, in which psi increases outwards for a positive current."""
    x, y = rr - R_AXIS, zz - Z_AXIS
    scale = (PSI_BOUNDARY - PSI_AXIS) / (4.0 * C**2 / 3.0)
    dpsi_dr, dpsi_dz = scale * 2.0 * x, scale * (2.0 * y + y**2 / C)
    return dpsi_dz / (2 * np.pi * rr), -dpsi_dr / (2 * np.pi * rr)


def _rho_tor_norm(psi_n):
    return np.sqrt(psi_n) * (1.3 - 0.3 * psi_n)


def _separatrix():
    """The core part of psi_n = 1, from the axis outwards in each direction."""
    points = []
    for angle in np.linspace(-np.pi / 2, 3 * np.pi / 2, 721)[1:-1]:
        s, c = np.sin(angle), np.cos(angle)
        cubic = s**3 / (3.0 * C)
        # r^2 + cubic r^3 rises from 0 to 4 C^2 / 3 or more up to its maximum, at
        # r = -2 / (3 cubic), or up to sqrt(4 C^2 / 3) for cubic >= 0.
        top = -2.0 / (3.0 * cubic) if cubic < 0 else 2.0 * C / np.sqrt(3.0)
        r = brentq(lambda r: r**2 + cubic * r**3 - 4.0 * C**2 / 3.0, 0.0, top)
        points.append((R_AXIS + r * c, Z_AXIS + r * s))
    points.append((R_AXIS, Z_AXIS - 2 * C))
    return np.array(points).T


def _diverted_ods(n_r=81, n_z=81, poloidal_field=True, toroidal_field=True, sign=1.0):
    """The single-null equilibrium; psi and its profile are multiplied by ``sign``."""
    r = np.linspace(0.9, 2.5, n_r)
    z = np.linspace(-1.6, 1.0, n_z)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    scale = PSI_BOUNDARY - PSI_AXIS
    psi = PSI_AXIS + scale * _normalized_flux(rr, zz)
    psi_n = np.linspace(0.0, 1.0, 201)
    fields = {"f": np.full(psi_n.size, F0)}
    if poloidal_field:
        fields["b_field_r"], fields["b_field_z"] = _poloidal_field(rr, zz)
    if toroidal_field:
        fields["b_field_tor"] = F0 / rr
    return _ods(
        r,
        z,
        sign * psi,
        sign * (PSI_AXIS + scale * psi_n),
        _rho_tor_norm(psi_n),
        _separatrix(),
        **fields,
    )


def test_import_keeps_the_private_flux_region_outside_the_plasma():
    """rho is rho_tor_norm(psi_n) in the core and exceeds 1 below the X-point.

    The grid is square, so the field and rho at the nodes also check that R and Z
    are not exchanged.
    """
    imported = MagneticConfiguration.from_omas(
        _diverted_ods(), grid=CylindricalGridResolution(n_r=81, n_z=81)
    )
    rr = np.asarray(imported.rphiz[:, 0, :, 0])
    zz = np.asarray(imported.rphiz[:, 0, :, 2])
    rho = np.asarray(imported.rho[:, 0])
    psi_n = _normalized_flux(rr, zz)
    below = zz - Z_AXIS < -2 * C
    away = np.abs(psi_n - 1.0) > 1e-3  # off the separatrix, which the outline traces
    core = (psi_n < 1.0) & ~below & away
    private = (psi_n < 1.0) & below & away
    assert core.sum() > 500 and private.sum() > 50
    np.testing.assert_allclose(rho[core], _rho_tor_norm(psi_n[core]), atol=1e-4)
    assert np.all(rho[~core & away] > 1.0)
    # Beyond the boundary rho grows by d rho_tor_norm / d psi_n = 0.2 per unit of
    # distance in psi_n from the separatrix, below the X-point as well.
    np.testing.assert_allclose(
        rho[private], 1.0 + 0.2 * (1.0 - psi_n[private]), atol=1e-3
    )

    b_r, b_phi, b_z = np.moveaxis(np.asarray(imported.magnetic_field[:, 0]), -1, 0)
    expected_r, expected_z = _poloidal_field(rr, zz)
    np.testing.assert_allclose(b_r, expected_r, atol=1e-12)
    np.testing.assert_allclose(b_z, expected_z, atol=1e-12)
    np.testing.assert_allclose(b_phi, F0 / rr, rtol=1e-12)


@pytest.mark.parametrize(
    "sign, ip",
    [(1.0, 1e6), (-1.0, 1e6), (1.0, -1e6)],
    ids=["cocos11", "psi_flipped", "ip_reversed"],
)
def test_import_derives_the_field_from_the_flux(sign, ip):
    """Without field components, B_pol follows from psi and the current, B_phi from f.

    The poloidal field circles the current, so flipping the sign of psi alone, as
    between COCOS 11 and 17, leaves it unchanged.
    """
    given = MagneticConfiguration.from_omas(
        _diverted_ods(), grid=CylindricalGridResolution(n_r=81, n_z=81)
    )
    ods = _diverted_ods(poloidal_field=False, toroidal_field=False, sign=sign)
    ods["equilibrium"]["time_slice"][0]["global_quantities"]["ip"] = ip
    derived = MagneticConfiguration.from_omas(
        ods, grid=CylindricalGridResolution(n_r=81, n_z=81)
    )
    expected = np.array(given.magnetic_field)
    expected[..., ::2] *= np.sign(ip)
    np.testing.assert_allclose(derived.magnetic_field, expected, atol=1e-10)
    np.testing.assert_allclose(derived.rho, given.rho, atol=1e-12)


def _transposed_psi(ods):
    profiles_2d = ods["equilibrium"]["time_slice"][0]["profiles_2d"][0]
    profiles_2d["psi"] = profiles_2d["psi"].T


def _flux_grid(ods):
    ods["equilibrium"]["time_slice"][0]["profiles_2d"][0]["grid_type"]["index"] = 2


def _no_outline(ods):
    del ods["equilibrium"]["time_slice"][0]["boundary"]


def _decreasing_r(ods):
    grid = ods["equilibrium"]["time_slice"][0]["profiles_2d"][0]["grid"]
    grid["dim1"] = grid["dim1"][::-1]


def _reversed_profile(ods):
    profiles_1d = ods["equilibrium"]["time_slice"][0]["profiles_1d"]
    profiles_1d["rho_tor_norm"] = profiles_1d["rho_tor_norm"][::-1]


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (_transposed_psi, "shape"),
        (_flux_grid, "rectangular"),
        (_no_outline, "boundary"),
        (_decreasing_r, "dim1"),
        (_reversed_profile, "rho_tor_norm"),
    ],
)
def test_import_rejects_data_it_cannot_read(corrupt, message):
    """Each departure from the IMAS conventions raises a ValueError naming it."""
    ods = _diverted_ods(n_r=81, n_z=61)
    corrupt(ods)
    with pytest.raises(ValueError, match=message):
        MagneticConfiguration.from_omas(ods)
