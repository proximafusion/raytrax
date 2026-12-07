"""Wave polarization vector for O- and X-mode in Stix coordinates."""

from typing import Literal

import jax
import jax.numpy as jnp
import jaxtyping as jt

from raytrax.physics import dispersion
from raytrax.types import ScalarFloat


def polarization(
    dielectric_tensor: jt.Complex[jax.Array, "3 3"],
    refractive_index_perp: ScalarFloat,
    refractive_index_para: ScalarFloat,
    frequency: ScalarFloat,
    cyclotron_frequency: ScalarFloat,
    mode: Literal["X", "O"],
) -> jt.Complex[jax.Array, "3"]:
    """Compute the normalized polarization vector in Stix coordinates.

    The O-mode solve enforces Gauss's law and the transverse wave equation
    projected onto the opposite circular polarization. For X-mode, Ey is fixed
    to 1. The result is normalized to unit length.

    Args:
        dielectric_tensor: Dielectric tensor as a 3x3 complex array.
        refractive_index_perp: Refractive index perpendicular to the magnetic field.
        refractive_index_para: Refractive index parallel to the magnetic field.
        frequency: Wave frequency (unused, kept for API compatibility).
        cyclotron_frequency: Electron cyclotron frequency (unused, kept for API compatibility).
        mode: Polarization mode, either "X" for extraordinary or "O" for ordinary.

    Returns:
        Normalized complex polarization vector [Ex, Ey, Ez].
    """
    if mode not in ("X", "O"):
        raise ValueError(f"mode must be 'X' or 'O', got {mode!r}.")

    D = dispersion.dispersion_tensor_stix(
        refractive_index_perp=refractive_index_perp,
        refractive_index_para=refractive_index_para,
        dielectric_tensor=dielectric_tensor,
    )

    def solve_o_mode():
        # On the propagating cold O branch N^2 < 1 for X < 1 (left circular
        # at parallel incidence) and N^2 > 1 for X > 1 (right circular).
        n_para = refractive_index_para
        n_perp = jnp.where(
            (refractive_index_perp == 0) & (n_para == 0), 1.0, refractive_index_perp
        )
        # The helicity can switch at N^2 = 1 only at X = 0 or X = 1,
        # where there is no absorption.
        helicity = jnp.where(refractive_index_perp**2 + n_para**2 > 1, 1j, -1j)

        # N . epsilon E = 0 and (1, helicity, 0) . D E = 0. At parallel
        # incidence the second equation selects Ey = helicity * Ex even
        # when the warm tensor is evaluated at the cold refractive index.
        gauss = n_perp * dielectric_tensor[0] + n_para * dielectric_tensor[2]
        transverse = D[0] + helicity * D[1]
        vector = jnp.cross(gauss, transverse)
        # At a degeneracy (e.g. vacuum) either transverse mode is allowed.
        reference = jnp.array([n_para, helicity * n_para, -n_perp])
        return jnp.where(jnp.all(vector == 0), reference, vector)

    def solve_x_mode():
        denom = (-D[0, 0]) * (-D[2, 2]) - (-D[0, 2]) ** 2
        ex = ((-D[2, 2]) * D[0, 1] + D[1, 2] * (-D[0, 2])) / denom
        ez = -(D[0, 1] * (-D[0, 2]) + D[1, 2] * (-D[0, 0])) / denom
        return jnp.array([ex, 1.0 + 0.0j, ez], dtype=jnp.complex128)

    p_unnorm = solve_o_mode() if mode == "O" else solve_x_mode()
    return p_unnorm / jnp.linalg.norm(p_unnorm)
