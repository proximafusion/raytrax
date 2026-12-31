"""VMEC Fourier-series evaluation: magnetic field and geometry on toroidal grids, and dV/dρ computation."""

from enum import Enum
from functools import partial

import interpax
import jax
import jax.numpy as jnp
import jaxtyping as jt
from beartype import beartype as typechecker

from raytrax.equilibrium.protocol import WoutLike


class FourierBasis(Enum):
    COS = "cos"
    SIN = "sin"


class FourierDerivative(Enum):
    NO = "no"
    TOROIDAL = "toroidal"
    POLOIDAL = "poloidal"


@partial(jax.jit, static_argnames=["basis", "derivative"])
@jt.jaxtyped(typechecker=typechecker)
def inverse_fourier_transform(
    fourier_coefficients: jt.Float[jax.Array, "n_fourier_coefficients n_rho"],
    poloidal_mode_numbers: jt.Int[jax.Array, " n_fourier_coefficients"],
    toroidal_mode_numbers: jt.Int[jax.Array, " n_fourier_coefficients"],
    rho_theta_phi: jt.Float[jax.Array, "n_rho n_theta n_phi rho_theta_phi=3"],
    basis: FourierBasis,
    derivative: FourierDerivative = FourierDerivative.NO,
) -> jt.Float[jax.Array, "n_rho n_theta n_phi"]:
    """Transform an array of Fourier coefficients into values on a toroidal grid."""
    m = poloidal_mode_numbers[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
    n = toroidal_mode_numbers[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
    theta = rho_theta_phi[jnp.newaxis, :, :, :, 1]
    phi = rho_theta_phi[jnp.newaxis, :, :, :, 2]
    angle = m * theta - n * phi
    coefficients = fourier_coefficients[:, :, jnp.newaxis, jnp.newaxis]
    if basis == FourierBasis.COS:
        if derivative == FourierDerivative.POLOIDAL:
            return jnp.sum(-m * coefficients * jnp.sin(angle), axis=0)
        elif derivative == FourierDerivative.TOROIDAL:
            return jnp.sum(n * coefficients * jnp.sin(angle), axis=0)
        else:
            return jnp.sum(coefficients * jnp.cos(angle), axis=0)
    elif basis == FourierBasis.SIN:
        if derivative == FourierDerivative.POLOIDAL:
            return jnp.sum(m * coefficients * jnp.cos(angle), axis=0)
        elif derivative == FourierDerivative.TOROIDAL:
            return jnp.sum(-n * coefficients * jnp.cos(angle), axis=0)
        else:
            return jnp.sum(coefficients * jnp.sin(angle), axis=0)


@jt.jaxtyped(typechecker=typechecker)
def interpolate_coefficients_radially(
    fourier_coefficients: jt.Float[jax.Array, "n_fourier_coefficients n_s"],
    normalized_toroidal_flux_in: jt.Float[jax.Array, " n_s "],
    normalized_effective_radius_out: jt.Float[jax.Array, " n_rho "],
) -> jt.Float[jax.Array, "n_fourier_coefficients n_rho"]:
    """Interpolate Fourier radially at the effective radius values provided."""
    return interpax.interp1d(
        normalized_effective_radius_out,
        jnp.sqrt(normalized_toroidal_flux_in),
        fourier_coefficients.T,
        extrap=True,
    ).T


@jt.jaxtyped(typechecker=typechecker)
def evaluate_rphiz_on_toroidal_grid(
    equilibrium: WoutLike,
    rho_theta_phi: jt.Float[jax.Array, "n_rho n_theta n_phi sthetaphi=3"],
) -> jt.Float[jax.Array, "n_rho n_theta n_phi rphiz=3"]:
    """Evaluate the cylindrical coordinates (r, phi, z) on a toroidal grid.

    For rho > 1, each Fourier coefficient continues linearly with its radial slope
    at the LCMS, so the geometry is continuously differentiable across it.
    """
    rho = rho_theta_phi[:, 0, 0, 0]
    r = inverse_fourier_transform(
        fourier_coefficients=_extrapolated_coefficients(equilibrium.rmnc, rho),
        poloidal_mode_numbers=equilibrium.xm,
        toroidal_mode_numbers=equilibrium.xn,
        rho_theta_phi=rho_theta_phi,
        basis=FourierBasis.COS,
    )
    z = inverse_fourier_transform(
        fourier_coefficients=_extrapolated_coefficients(equilibrium.zmns, rho),
        poloidal_mode_numbers=equilibrium.xm,
        toroidal_mode_numbers=equilibrium.xn,
        rho_theta_phi=rho_theta_phi,
        basis=FourierBasis.SIN,
    )
    if equilibrium.lasym:
        assert equilibrium.rmns is not None and equilibrium.zmnc is not None
        r += inverse_fourier_transform(
            fourier_coefficients=_extrapolated_coefficients(equilibrium.rmns, rho),
            poloidal_mode_numbers=equilibrium.xm,
            toroidal_mode_numbers=equilibrium.xn,
            rho_theta_phi=rho_theta_phi,
            basis=FourierBasis.SIN,
        )
        z += inverse_fourier_transform(
            fourier_coefficients=_extrapolated_coefficients(equilibrium.zmnc, rho),
            poloidal_mode_numbers=equilibrium.xm,
            toroidal_mode_numbers=equilibrium.xn,
            rho_theta_phi=rho_theta_phi,
            basis=FourierBasis.COS,
        )
    phi = rho_theta_phi[:, :, :, 2]
    return jnp.stack([r, phi, z], axis=-1)


def _series_on_toroidal_grid(
    cos: jax.Array | None,
    sin: jax.Array | None,
    s: jax.Array,
    modes: tuple[jax.Array, jax.Array],
    rho: jax.Array,
    rho_theta_phi: jax.Array,
    derivative: FourierDerivative = FourierDerivative.NO,
) -> jax.Array:
    """Sum of the cosine and sine series of a quantity.

    A stellarator symmetric equilibrium has only one of the two: the other is None.
    """
    # R and B have the cosine series, Z the sine series in a symmetric equilibrium.
    terms = [(cos, FourierBasis.COS), (sin, FourierBasis.SIN)]
    values = [
        inverse_fourier_transform(
            fourier_coefficients=interpolate_coefficients_radially(
                fourier_coefficients=jnp.asarray(coefficients),
                normalized_toroidal_flux_in=s,
                normalized_effective_radius_out=rho,
            ),
            poloidal_mode_numbers=modes[0],
            toroidal_mode_numbers=modes[1],
            rho_theta_phi=rho_theta_phi,
            basis=basis,
            derivative=derivative,
        )
        for coefficients, basis in terms
        if coefficients is not None
    ]
    return jnp.sum(jnp.stack(values), axis=0)


def _extrapolated_coefficients(
    fourier_coefficients: jt.Float[jax.Array, "n_fourier_coefficients n_s"],
    rho: jt.Float[jax.Array, " n_rho"],
) -> jt.Float[jax.Array, "n_fourier_coefficients n_rho"]:
    sqrt_s = jnp.sqrt(jnp.linspace(0, 1, fourier_coefficients.shape[1]))
    spline = interpax.Interpolator1D(
        sqrt_s, jnp.asarray(fourier_coefficients).T, extrap=True
    )
    return extrapolate_coefficients(spline, rho).T


def extrapolate_coefficients(
    spline: interpax.Interpolator1D, rho: jt.Float[jax.Array, " n_rho"]
) -> jax.Array:
    """Spline values at rho, continued linearly beyond rho = 1 with the slope there."""
    rho_inside = jnp.clip(rho, 0.0, 1.0)
    step = (rho - rho_inside).reshape(-1, *[1] * (spline.f.ndim - 1))
    return spline(rho_inside) + step * spline(jnp.ones(1), dx=1)


@jt.jaxtyped(typechecker=typechecker)
def evaluate_magnetic_field_on_toroidal_grid(
    equilibrium: WoutLike,
    rho_theta_phi: jt.Float[jax.Array, "n_rho n_theta n_phi sthetaphi=3"],
) -> jt.Float[jax.Array, "n_rho n_theta n_phi bxyz=3"]:
    """Evaluate the cartesian components of the magnetic field on a toroidal grid.

    For rho > 1, the magnetic field is extrapolated by holding it constant at the
    rho=1 value to provide smooth behavior at the plasma boundary.
    """
    ds = 1 / (equilibrium.ns - 1)
    s_half = jnp.linspace(ds / 2, 1 - ds / 2, equilibrium.ns - 1)
    s_full = jnp.linspace(0, 1, equilibrium.ns)
    rho = rho_theta_phi[:, 0, 0, 0]

    # Clamp rho to [0, 1] for Fourier evaluation (will extrapolate for rho > 1 later)
    rho_clamped = jnp.clip(rho, 0.0, 1.0)

    series = partial(
        _series_on_toroidal_grid,
        rho=rho_clamped,
        rho_theta_phi=rho_theta_phi,
    )
    modes = (equilibrium.xm, equilibrium.xn)
    modes_nyq = (equilibrium.xm_nyq, equilibrium.xn_nyq)
    b_theta, b_phi = (
        series(
            cos=None if cos is None else cos[:, 1:],
            sin=None if sin is None else sin[:, 1:],
            s=s_half,
            modes=modes_nyq,
        )
        for cos, sin in (
            (equilibrium.bsupumnc, equilibrium.bsupumns),
            (equilibrium.bsupvmnc, equilibrium.bsupvmns),
        )
    )
    r_series = partial(
        series, cos=equilibrium.rmnc, sin=equilibrium.rmns, s=s_full, modes=modes
    )
    z_series = partial(
        series, cos=equilibrium.zmnc, sin=equilibrium.zmns, s=s_full, modes=modes
    )
    r = r_series()
    dr_dtheta = r_series(derivative=FourierDerivative.POLOIDAL)
    dz_dtheta = z_series(derivative=FourierDerivative.POLOIDAL)
    dr_dphi = r_series(derivative=FourierDerivative.TOROIDAL)
    dz_dphi = z_series(derivative=FourierDerivative.TOROIDAL)
    phi = rho_theta_phi[:, :, :, 2]
    # See eq. (3.68) of https://arxiv.org/abs/2502.04374
    dxyz_dtheta = jnp.stack(
        [dr_dtheta * jnp.cos(phi), dr_dtheta * jnp.sin(phi), dz_dtheta], axis=-1
    )
    # See eq. (3.69) of https://arxiv.org/abs/2502.04374
    dxyz_dphi = jnp.stack(
        [
            dr_dphi * jnp.cos(phi) - r * jnp.sin(phi),
            dr_dphi * jnp.sin(phi) + r * jnp.cos(phi),
            dz_dphi,
        ],
        axis=-1,
    )
    return b_theta[..., jnp.newaxis] * dxyz_dtheta + b_phi[..., jnp.newaxis] * dxyz_dphi


@jt.jaxtyped(typechecker=typechecker)
def dvolume_drho(
    equilibrium: WoutLike, rho: jt.Float[jax.Array, " n_rho"]
) -> jt.Float[jax.Array, " n_rho"]:
    """Compute the derivative of the volume with respect to the effective radius."""
    # gmnc lives on the half grid like bsupumnc; column 0 is an unused axis slot.
    ds = 1 / (equilibrium.ns - 1)
    s_half = jnp.linspace(ds / 2, 1 - ds / 2, equilibrium.ns - 1)
    g00_coefficients = jnp.asarray(equilibrium.gmnc)[0:1, 1:]
    g00_interpolated = interpolate_coefficients_radially(
        fourier_coefficients=g00_coefficients,
        normalized_toroidal_flux_in=s_half,
        normalized_effective_radius_out=rho,
    )
    g00 = g00_interpolated[0, :]
    # dV/ds = (2π)² g00 where s = ρ² (normalised toroidal flux).
    # By the chain rule dV/dρ = dV/ds × ds/dρ = (2π)² g00 × 2ρ.
    return (2 * jnp.pi) ** 2 * jnp.abs(g00) * 2 * rho
