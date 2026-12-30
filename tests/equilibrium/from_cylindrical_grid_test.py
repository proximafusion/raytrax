"""MagneticConfiguration.from_cylindrical_grid against the VMEC import, on W7-X.

See `tests/data/README.md` for how the gridded test data was generated.
"""

import gzip
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest
import vmecpp
from scipy.io import FortranFile

from raytrax import Beam, RadialProfiles, trace
from raytrax.equilibrium.interpolate import (
    MagneticConfiguration,
    build_magnetic_field_interpolator,
    build_rho_interpolator,
)
from raytrax.examples import w7x

_DATA_DIR = Path(__file__).parent.parent / "data"
_PHIEDGE = -1.847
"""Toroidal flux of `get_w7x_equilibrium`, in Wb."""


def _trace(configuration: MagneticConfiguration, theta_tor_deg: float):
    rho = np.linspace(0, 1, 45)
    profiles = RadialProfiles(
        rho=jnp.array(rho),
        electron_density=jnp.array(0.75 * (1 - rho**2)),
        electron_temperature=jnp.array(3.0 * (1 - rho**2)),
    )
    beam = Beam(
        position=jnp.array(w7x.PortA.D1.cartesian),
        direction=jnp.array(
            w7x.w7x_aiming_angles_to_direction(0.0, theta_tor_deg, 0.094)
        ),
        frequency=jnp.array(140e9),
        mode="X",
        power=1e6,
    )
    return trace(configuration, profiles, beam)


def _assert_same_deposition(actual: MagneticConfiguration, expected, rho_atol):
    for theta_tor_deg in (0.0, 15.0):
        a = _trace(actual, theta_tor_deg)
        e = _trace(expected, theta_tor_deg)
        np.testing.assert_allclose(
            a.absorbed_power_fraction, e.absorbed_power_fraction, rtol=0, atol=1e-2
        )
        np.testing.assert_allclose(
            a.deposition_rho_mean, e.deposition_rho_mean, rtol=0, atol=rho_atol
        )


def _field_error_inside(
    actual: MagneticConfiguration, expected: MagneticConfiguration, rho_max: float
) -> np.ndarray:
    """|B_actual - B_expected| / |B_expected| at the nodes of `expected` where
    rho < `rho_max`."""
    inside = np.asarray(expected.rho) < rho_max
    nodes = np.asarray(expected.rphiz)[inside].T
    field = jax.vmap(build_magnetic_field_interpolator(actual))(*nodes)
    reference = np.asarray(expected.magnetic_field)[inside]
    return np.linalg.norm(field - reference, axis=-1) / np.linalg.norm(
        reference, axis=-1
    )


@pytest.fixture(scope="module")
def mgrid_axes_and_field():
    """Axes and (n_r, n_phi, n_z, 3) field of the MAKEGRID file."""
    with netCDF4.Dataset(_DATA_DIR / "w7x_vacuum_mgrid.nc") as f:
        n_phi = int(f["kp"][...])
        r = np.linspace(float(f["rmin"][...]), float(f["rmax"][...]), int(f["ir"][...]))
        z = np.linspace(float(f["zmin"][...]), float(f["zmax"][...]), int(f["jz"][...]))
        phi = np.arange(n_phi) * 2 * np.pi / int(f["nfp"][...]) / n_phi
        # MAKEGRID stores (phi, z, r).
        field = np.stack(
            [np.asarray(f[name][...]) for name in ("br_001", "bp_001", "bz_001")],
            axis=-1,
        ).transpose(2, 0, 1, 3)
    return r, phi, z, field


def test_vacuum_mgrid_matches_vmec(mgrid_axes_and_field, tmp_path):
    """The coil field on the MAKEGRID grid equals the field that the VMEC import
    finds by coordinate inversion of the vacuum equilibrium in the same coils."""
    r, phi, z, field = mgrid_axes_and_field
    wout_path = tmp_path / "wout_w7x_vacuum.nc"
    wout_path.write_bytes(
        gzip.decompress((_DATA_DIR / "wout_w7x_vacuum.nc.gz").read_bytes())
    )
    reference = MagneticConfiguration.from_vmec_wout(
        vmecpp.VmecWOut.from_wout_file(wout_path)
    )

    gridded = MagneticConfiguration.from_cylindrical_grid(
        r=r,
        phi=phi,
        z=z,
        magnetic_field=field,
        rho=np.full(field.shape[:3], np.nan),
        nfp=reference.nfp,
    )

    error = _field_error_inside(gridded, reference, rho_max=1.0)
    assert error.mean() < 1e-3
    assert error.max() < 1e-2


def _read_hint_snapshot(path: Path):
    """Axes, (n_r, n_phi, n_z, 3) field in T and (n_r, n_phi, n_z) pressure of the
    first snapshot of a HINT fields file."""
    with FortranFile(path, "r") as f:
        f.read_ints()  # step
        f.read_reals()  # time
        n_r, n_z, n_phi, nfp = f.read_ints()
        r_min, z_min, r_max, z_max = f.read_reals()
        # HINT stores (phi, z, r) with components (R, phi, Z).
        field = f.read_reals().reshape(n_phi, n_z, n_r, 3).transpose(2, 0, 1, 3)
        f.read_reals()  # velocity
        pressure = f.read_reals().reshape(n_phi, n_z, n_r).transpose(2, 0, 1)
    r = np.linspace(r_min, r_max, n_r)
    phi = np.arange(n_phi) * 2 * np.pi / nfp / n_phi
    z = np.linspace(z_min, z_max, n_z)
    return r, phi, z, field, pressure, int(nfp)


def _toroidal_flux_label(r, z, b_phi, pressure):
    """HINT gives no flux coordinates, but its pressure labels the flux surfaces:
    rho is the root of the toroidal flux inside each pressure contour, normalised to
    that of the VMEC boundary. NaN below the lowest contour."""
    plane = pressure.shape[1] // 2
    levels = np.linspace(0.01, 1.0, 100) * pressure.max()
    inside = pressure[:, plane] >= levels[:, None, None]
    flux = np.abs(np.sum(inside * b_phi[:, plane], axis=(1, 2)))
    flux *= (r[1] - r[0]) * (z[1] - z[0])
    rho = np.sqrt(np.interp(pressure, levels, flux) / abs(_PHIEDGE))
    return np.where(pressure >= levels[0], rho, np.nan)


def test_hint_matches_vmec(w7x_magnetic_configuration, tmp_path):
    """A HINT equilibrium with the pressure and flux of the bundled W7-X input has
    the field and flux surfaces of the VMEC equilibrium."""
    fields_path = tmp_path / "w7x_hint.fort23"
    fields_path.write_bytes(
        gzip.decompress((_DATA_DIR / "w7x_hint.fort23.gz").read_bytes())
    )
    r, phi, z, field, pressure, nfp = _read_hint_snapshot(fields_path)

    gridded = MagneticConfiguration.from_cylindrical_grid(
        r=r,
        phi=phi,
        z=z,
        magnetic_field=field,
        rho=_toroidal_flux_label(r, z, field[..., 1], pressure),
        nfp=nfp,
    )

    reference = w7x_magnetic_configuration
    error = _field_error_inside(gridded, reference, rho_max=0.9)
    assert error.max() < 3e-2
    core = np.asarray(reference.rho) < 0.9
    rho = jax.vmap(build_rho_interpolator(gridded))(
        *np.asarray(reference.rphiz)[core].T
    )
    # HINT's surfaces sit a few cm inboard of VMEC's.
    np.testing.assert_allclose(rho, np.asarray(reference.rho)[core], rtol=0, atol=0.25)


def _torus_on_grid(phi: np.ndarray, nfp: int):
    """Circular torus R0 = 3, a = 1 with B_phi = 2.5 R0 / R on an (R, phi, Z) grid."""
    r = np.linspace(1.5, 4.5, 61)
    z = np.linspace(-1.5, 1.5, 61)
    r_3d, phi_3d, z_3d = np.meshgrid(r, phi, z, indexing="ij")
    rho = np.hypot(r_3d - 3.0, z_3d)
    rho = np.where(rho <= 1.2, rho, np.nan)
    # B_R is odd under the stellarator mirror, so the reduction to the fundamental
    # domain has to flip its sign.
    b_r = 0.1 * z_3d * np.cos(nfp * phi_3d)
    magnetic_field = np.stack([b_r, 2.5 * 3.0 / r_3d, 0.0 * r_3d], axis=-1)
    return r, z, magnetic_field, rho


def test_volume_of_a_torus():
    """dV/drho of a circular torus is 4 pi^2 R0 a^2 rho."""
    nfp = 5
    phi = np.linspace(0, np.pi / nfp, 6)
    r, z, magnetic_field, rho = _torus_on_grid(phi, nfp)

    configuration = MagneticConfiguration.from_cylindrical_grid(
        r=r, phi=phi, z=z, magnetic_field=magnetic_field, rho=rho, nfp=nfp
    )

    inner = configuration.rho_1d > 0.1
    np.testing.assert_allclose(
        configuration.dvolume_drho[inner],
        4 * np.pi**2 * 3.0 * configuration.rho_1d[inner],
        rtol=2e-2,
        atol=0,
    )
    total = jnp.trapezoid(configuration.dvolume_drho, configuration.rho_1d)
    np.testing.assert_allclose(total, 2 * np.pi**2 * 3.0, rtol=5e-3, atol=0)


def test_a_field_period_reduces_to_the_fundamental_domain():
    """A whole field period gives the same configuration as its fundamental domain,
    and the average with the mirror image removes an asymmetric perturbation."""
    nfp = 5
    n_phi = 10
    period = np.linspace(0, 2 * np.pi / nfp, n_phi, endpoint=False)
    r, z, magnetic_field, rho = _torus_on_grid(period, nfp)
    perturbation = 1e-3 * np.random.default_rng(0).standard_normal(magnetic_field.shape)
    half = slice(0, n_phi // 2 + 1)

    from_period = MagneticConfiguration.from_cylindrical_grid(
        r=r,
        phi=period,
        z=z,
        magnetic_field=magnetic_field + perturbation,
        rho=rho,
        nfp=nfp,
    )
    from_half = MagneticConfiguration.from_cylindrical_grid(
        r=r,
        phi=period[half],
        z=z,
        magnetic_field=magnetic_field[:, half],
        rho=rho[:, half],
        nfp=nfp,
    )

    np.testing.assert_allclose(from_period.rphiz, from_half.rphiz, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        from_period.magnetic_field, from_half.magnetic_field, rtol=0, atol=5e-3
    )
    np.testing.assert_allclose(
        from_period.dvolume_drho, from_half.dvolume_drho, rtol=0, atol=1e-4
    )
    b_r_plane = np.asarray(from_period.magnetic_field[:, 0, :, 0])
    np.testing.assert_allclose(b_r_plane, -b_r_plane[:, ::-1], rtol=0, atol=1e-7)


def test_gridded_vmec_import_traces_identically(w7x_magnetic_configuration):
    """A configuration built from the gridded B and rho of a VMEC import traces the
    same rays, and its dV/drho, computed from the grid, matches VMEC's."""
    reference = w7x_magnetic_configuration
    rphiz = reference.rphiz

    gridded = MagneticConfiguration.from_cylindrical_grid(
        r=rphiz[:, 0, 0, 0],
        phi=rphiz[0, :, 0, 1],
        z=rphiz[0, 0, :, 2],
        magnetic_field=reference.magnetic_field,
        rho=reference.rho,
        nfp=reference.nfp,
    )

    inner = (reference.rho_1d > 0.1) & (reference.rho_1d < 0.95)
    np.testing.assert_allclose(
        gridded.dvolume_drho[inner],
        reference.dvolume_drho[inner],
        rtol=3e-2,
        atol=0,
    )
    _assert_same_deposition(gridded, reference, rho_atol=5e-3)
