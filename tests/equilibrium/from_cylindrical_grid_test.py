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
from raytrax.plot import plot2d
from raytrax.tracer import solver
from raytrax.tracer.buffers import Interpolators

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
    # The half field period, which is what a symmetric configuration needs.
    half = n_phi // 2 + 1
    return r, phi[:half], z, field[:, :half]


def test_vacuum_mgrid_matches_vmec(mgrid_axes_and_field):
    """The coil field on the MAKEGRID grid equals the field that the VMEC import
    finds by coordinate inversion of the vacuum equilibrium in the same coils."""
    r, phi, z, field = mgrid_axes_and_field
    vmec_input = vmecpp.VmecInput.from_file(
        Path(w7x.__file__).parent.parent / "equilibrium" / "data" / "w7x.json"
    )
    # Free boundary: the bundled boundary is that of the finite-beta plasma, which
    # is no flux surface of the vacuum field.
    vmec_input.lfreeb = True
    vmec_input.mgrid_file = str(_DATA_DIR / "w7x_vacuum_mgrid.nc")
    vmec_input.extcur = np.array([1.0])
    vmec_input.phiedge = _PHIEDGE
    vmec_input.pres_scale = 0.0
    vmec_input.curtor = 0.0
    vmec_input.ns_array = np.array([13, 25])
    vmec_input.ftol_array = np.array([1e-10, 1e-10])
    vmec_input.niter_array = np.array([5000, 20000])
    vmec_input.nvacskip = 6
    reference = MagneticConfiguration.from_vmec_wout(
        vmecpp.run(vmec_input, verbose=False).wout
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
    half = n_phi // 2 + 1
    return r, phi[:half], z, field[:, :half], pressure[:, :half], int(nfp)


def _toroidal_flux_label(r, z, b_phi, pressure):
    """HINT gives no flux coordinates, but its pressure labels the flux surfaces:
    rho is the root of the toroidal flux inside each pressure contour, normalised to
    that of the VMEC boundary. NaN below the lowest contour."""
    plane = -1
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


def _field_and_rho_at(configuration: MagneticConfiguration, position: np.ndarray):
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


def _points_around_the_torus():
    """Points inside the torus of `_torus_on_grid` at all toroidal angles."""
    rng = np.random.default_rng(0)
    r = rng.uniform(2.4, 3.6, 200)
    phi = rng.uniform(-np.pi, np.pi, 200)
    z = rng.uniform(-0.6, 0.6, 200)
    return r, phi, z, np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)


def test_a_symmetric_field_on_the_whole_period_equals_the_half_period():
    nfp = 5
    period = np.linspace(0, 2 * np.pi / nfp, 16, endpoint=False)
    r, z, magnetic_field, rho = _torus_on_grid(period, nfp)
    half = slice(0, 9)

    whole = MagneticConfiguration.from_cylindrical_grid(
        r=r, phi=period, z=z, magnetic_field=magnetic_field, rho=rho, nfp=nfp
    )
    symmetric = MagneticConfiguration.from_cylindrical_grid(
        r=r,
        phi=period[half],
        z=z,
        magnetic_field=magnetic_field[:, half],
        rho=rho[:, half],
        nfp=nfp,
    )

    *_, position = _points_around_the_torus()
    for actual, expected in zip(
        _field_and_rho_at(whole, position), _field_and_rho_at(symmetric, position)
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        whole.dvolume_drho, symmetric.dvolume_drho, rtol=0, atol=1e-3
    )
    # The cold O1 resonance of 70 GHz lies on the magnetic axis. The beam crosses
    # it at an angle, so that the ray passes through several phi planes.
    rho_1d = np.linspace(0, 1, 45)
    profiles = RadialProfiles(
        rho=jnp.array(rho_1d),
        electron_density=jnp.array(0.3 * (1 - rho_1d**2)),
        electron_temperature=jnp.array(3.0 * (1 - rho_1d**2)),
    )
    beam = Beam(
        position=jnp.array([4.2, 0.0, 0.1]),
        direction=jnp.array([-1.0, 0.3, 0.0]) / np.linalg.norm([1.0, 0.3]),
        frequency=jnp.array(70e9),
        mode="O",
        power=1e6,
    )
    actual = trace(whole, profiles, beam)
    expected = trace(symmetric, profiles, beam)
    assert expected.absorbed_power_fraction > 0.1
    np.testing.assert_allclose(
        actual.absorbed_power_fraction,
        expected.absorbed_power_fraction,
        rtol=0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        actual.deposition_rho_mean, expected.deposition_rho_mean, rtol=0, atol=1e-4
    )


def test_an_asymmetric_field_is_not_mirrored():
    """B_R = 0.1 cos(nfp phi) and surfaces displaced by 0.1 sin(nfp phi) in Z both
    break stellarator symmetry."""
    nfp = 5
    phi = np.linspace(0, 2 * np.pi / nfp, 32, endpoint=False)
    r, z, _, _ = _torus_on_grid(phi, nfp)
    r_3d, phi_3d, z_3d = np.meshgrid(r, phi, z, indexing="ij")
    magnetic_field = np.stack(
        [0.1 * np.cos(nfp * phi_3d), 2.5 * 3.0 / r_3d, 0.0 * r_3d], axis=-1
    )
    rho = np.hypot(r_3d - 3.0, z_3d - 0.1 * np.sin(nfp * phi_3d))

    configuration = MagneticConfiguration.from_cylindrical_grid(
        r=r, phi=phi, z=z, magnetic_field=magnetic_field, rho=rho, nfp=nfp
    )

    r_p, phi_p, z_p, position = _points_around_the_torus()
    field, rho_p = _field_and_rho_at(configuration, position)
    b_r = field[:, 0] * np.cos(phi_p) + field[:, 1] * np.sin(phi_p)
    np.testing.assert_allclose(b_r, 0.1 * np.cos(nfp * phi_p), rtol=0, atol=5e-4)
    expected_rho = np.hypot(r_p - 3.0, z_p - 0.1 * np.sin(nfp * phi_p))
    np.testing.assert_allclose(rho_p, expected_rho, rtol=0, atol=2e-3)
    # Displacing the surfaces vertically leaves the volume inside them unchanged.
    inner = (configuration.rho_1d > 0.1) & (configuration.rho_1d < 1.0)
    np.testing.assert_allclose(
        configuration.dvolume_drho[inner],
        4 * np.pi**2 * 3.0 * configuration.rho_1d[inner],
        rtol=2e-2,
        atol=0,
    )
    # A plane in the last cell before the period, which wraps around to phi = 0.
    phi_slice = 0.99 * 2 * np.pi / nfp
    rz = plot2d.interpolate_rz_slice(configuration, phi_slice, n_r=50, n_z=50)
    inside = np.isfinite(rz.rho)
    np.testing.assert_allclose(
        rz.rho[inside],
        np.hypot(rz.R - 3.0, rz.Z - 0.1 * np.sin(nfp * phi_slice))[inside],
        rtol=0,
        atol=2e-2,
    )
