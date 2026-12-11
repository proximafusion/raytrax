r"""Axisymmetric equilibria from the IMAS ``equilibrium`` IDS of an OMAS data structure.

The poloidal flux and the magnetic field given on the rectangular $(R, Z)$ grid of a
time slice are resampled onto a uniform grid with bicubic splines. Inside the last
closed flux surface $\rho$ is ``rho_tor_norm`` of the normalized poloidal flux. Beyond
it, in the scrape-off layer and in the private flux region below an X-point alike,
$\rho$ grows with the distance in normalized flux from the separatrix, continuing
``rho_tor_norm`` with its slope at the boundary.
"""

from collections.abc import Callable
from typing import Any

import matplotlib.path
import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

_RECTANGULAR = 1  # grid_type.index of a rectangular (R, Z) grid in IMAS


def cylindrical_grid_for_omas_equilibrium(
    ods: Any, time_index: int, n_r: int, n_z: int
) -> np.ndarray:
    r"""$(R, \phi, Z, \rho, B_R, B_\phi, B_Z)$ on a uniform $(R, Z)$ grid.

    The grid spans the ``profiles_2d`` grid of the time slice with ``n_r`` by
    ``n_z`` nodes in the plane $\phi = 0$; the result has shape
    ``(n_r, 1, n_z, 7)``.
    """
    time_slice = _get(ods, "equilibrium", "time_slice", time_index)
    profiles_2d = _rectangular_profiles_2d(time_slice)
    r = _axis(profiles_2d, "dim1")
    z = _axis(profiles_2d, "dim2")
    shape = (r.size, z.size)
    flux = RectBivariateSpline(r, z, _array(profiles_2d, "psi", shape))
    psi_axis, psi_boundary, rho_of = _rho_of_flux(time_slice)

    r_grid = np.linspace(r[0], r[-1], n_r)
    z_grid = np.linspace(z[0], z[-1], n_z)
    r_nodes, z_nodes = np.meshgrid(r_grid, z_grid, indexing="ij")
    psi_n = (flux(r_grid, z_grid) - psi_axis) / (psi_boundary - psi_axis)
    outline = _get(time_slice, "boundary", "outline")
    lcfs = matplotlib.path.Path(
        np.column_stack([_vector(outline, "r"), _vector(outline, "z")])
    )
    inside = lcfs.contains_points(
        np.column_stack([r_nodes.ravel(), z_nodes.ravel()])
    ).reshape(r_nodes.shape)
    rho = rho_of(np.where(inside, psi_n, 1.0 + np.abs(psi_n - 1.0)))

    if _has(profiles_2d, "b_field_r") and _has(profiles_2d, "b_field_z"):
        b_r = _resampled(r, z, _array(profiles_2d, "b_field_r", shape), r_grid, z_grid)
        b_z = _resampled(r, z, _array(profiles_2d, "b_field_z", shape), r_grid, z_grid)
    else:
        # psi is in Wb in every IMAS version, and the poloidal field circles the
        # current: B_pol = sign grad(phi) x grad(psi) / 2 pi.
        ip = float(_get(time_slice, "global_quantities", "ip"))
        sign = np.sign(ip) * np.sign(psi_boundary - psi_axis)
        b_r = sign * flux(r_grid, z_grid, dy=1) / (2.0 * np.pi * r_nodes)
        b_z = -sign * flux(r_grid, z_grid, dx=1) / (2.0 * np.pi * r_nodes)
    toroidal = [n for n in ("b_field_phi", "b_field_tor") if _has(profiles_2d, n)]
    if toroidal:
        b_phi = _resampled(
            r, z, _array(profiles_2d, toroidal[0], shape), r_grid, z_grid
        )
    else:
        f = _profile(time_slice, "f")
        f_of = PchipInterpolator(np.sqrt(_normalized_flux(time_slice)), f)
        plasma = inside & (psi_n < 1.0)
        b_phi = np.where(plasma, f_of(np.sqrt(np.clip(psi_n, 0.0, 1.0))), f[-1])
        b_phi = b_phi / r_nodes

    columns = [r_nodes, np.zeros_like(r_nodes), z_nodes, rho, b_r, b_phi, b_z]
    return np.stack(columns, axis=-1)[:, None]


def dvolume_drho_omas(ods: Any, time_index: int, rho: np.ndarray) -> np.ndarray:
    r"""$dV/d\rho$ at ``rho`` from ``profiles_1d.volume``.

    The volume is interpolated as a function of $\rho^2$, in which it is smooth
    through the magnetic axis.
    """
    time_slice = _get(ods, "equilibrium", "time_slice", time_index)
    rho_tor_norm = _profile(time_slice, "rho_tor_norm")
    volume = PchipInterpolator(rho_tor_norm**2, _profile(time_slice, "volume"))
    return 2.0 * rho * volume.derivative()(rho**2)


def _rho_of_flux(
    time_slice: Any,
) -> tuple[float, float, Callable[[np.ndarray], np.ndarray]]:
    """Axis and boundary flux, and rho as a function of the normalized flux."""
    psi = _profile(time_slice, "psi")
    rho_tor_norm = _profile(time_slice, "rho_tor_norm")
    psi_n = _normalized_flux(time_slice)
    if not np.all(np.diff(psi_n) > 0) or not np.all(np.diff(rho_tor_norm) > 0):
        raise ValueError(
            "profiles_1d.psi must be monotonic and profiles_1d.rho_tor_norm "
            "increasing from the magnetic axis to the boundary."
        )
    # rho_tor_norm is smooth in sqrt(psi_n), which is linear in the distance from
    # the axis.
    spline = PchipInterpolator(np.sqrt(psi_n), rho_tor_norm)
    slope = spline.derivative()(1.0) / 2.0  # d rho / d psi_n at the boundary

    def rho_of(psi_n: np.ndarray) -> np.ndarray:
        inner = spline(np.sqrt(np.clip(psi_n, 0.0, 1.0)))
        return np.where(psi_n <= 1.0, inner, rho_tor_norm[-1] + slope * (psi_n - 1.0))

    return float(psi[0]), float(psi[-1]), rho_of


def _normalized_flux(time_slice: Any) -> np.ndarray:
    psi = _profile(time_slice, "psi")
    return (psi - psi[0]) / (psi[-1] - psi[0])


def _rectangular_profiles_2d(time_slice: Any) -> Any:
    profiles_2d = _get(time_slice, "profiles_2d")
    for i in range(len(profiles_2d)):
        if (
            _has(profiles_2d, i, "grid_type", "index")
            and int(profiles_2d[i]["grid_type"]["index"]) == _RECTANGULAR
        ):
            return profiles_2d[i]
    raise ValueError(
        "The time slice has no profiles_2d entry on a rectangular (R, Z) grid "
        "(grid_type.index = 1)."
    )


def _axis(profiles_2d: Any, name: str) -> np.ndarray:
    values = _vector(_get(profiles_2d, "grid"), name)
    if values.size < 4 or not np.all(np.diff(values) > 0):
        raise ValueError(
            f"profiles_2d.grid.{name} must increase strictly over at least 4 points."
        )
    return values


def _array(profiles_2d: Any, name: str, shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(_get(profiles_2d, name), dtype=float)
    if values.shape != shape:
        raise ValueError(
            f"profiles_2d.{name} has shape {values.shape}; IMAS orders it as "
            f"(grid.dim1, grid.dim2) = (R, Z), which is {shape}."
        )
    return values


def _profile(time_slice: Any, name: str) -> np.ndarray:
    values = _vector(_get(time_slice, "profiles_1d"), name)
    if values.size != _vector(_get(time_slice, "profiles_1d"), "psi").size:
        raise ValueError(f"profiles_1d.{name} and profiles_1d.psi differ in length.")
    return values


def _vector(node: Any, name: str) -> np.ndarray:
    return np.asarray(_get(node, name), dtype=float).reshape(-1)


def _resampled(
    r: np.ndarray,
    z: np.ndarray,
    values: np.ndarray,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
) -> np.ndarray:
    return RectBivariateSpline(r, z, values)(r_grid, z_grid)


def _has(node: Any, *path: str | int) -> bool:
    for key in path:
        if isinstance(key, int):
            if not 0 <= key < len(node):
                return False
        elif key not in node:
            return False
        node = node[key]
    return True


def _get(node: Any, *path: str | int) -> Any:
    """The entry at ``path`` of a nested IMAS structure; a ValueError names a gap."""
    if not _has(node, *path):
        location = ".".join(str(key) for key in path)
        raise ValueError(f"The OMAS data structure has no {location}.")
    for key in path:
        node = node[key]
    return node
