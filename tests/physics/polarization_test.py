import jax
import jax.numpy as jnp
import numpy as np
import pytest

from raytrax.physics import dielectric_tensor, dispersion, polarization

jax.config.update("jax_enable_x64", True)

_FREQUENCY = 220.0e9  # Hz
_PLASMA_FREQUENCY = 160.0e9  # Hz
_CYCLOTRON_FREQUENCY = 232.0e9  # Hz


def _cold_setup(mode: str):
    """Return (n_perp, n_para, eps) at the Appleton-Hartree root for the given mode."""
    X = (_PLASMA_FREQUENCY / _FREQUENCY) ** 2
    Y = _CYCLOTRON_FREQUENCY / _FREQUENCY
    # perpendicular propagation (sin²θ = 1): simplest non-trivial case
    n2 = dispersion._dispersion_appleton_hartee(X=X, Y=Y, sin2theta=1.0, mode=mode)
    n_perp = float(jnp.sqrt(n2))
    n_para = 0.0
    eps = dielectric_tensor.cold_dielectric_tensor(
        frequency=_FREQUENCY,
        plasma_frequency=_PLASMA_FREQUENCY,
        cyclotron_frequency=_CYCLOTRON_FREQUENCY,
    )
    return n_perp, n_para, eps


@pytest.mark.parametrize("mode", ["X", "O"])
def test_polarization_shape_and_norm(mode):
    n_perp, n_para, eps = _cold_setup(mode)
    pol = polarization.polarization(
        dielectric_tensor=eps,
        refractive_index_perp=n_perp,
        refractive_index_para=n_para,
        frequency=_FREQUENCY,
        cyclotron_frequency=_CYCLOTRON_FREQUENCY,
        mode=mode,
    )
    assert pol.shape == (3,)
    np.testing.assert_allclose(jnp.linalg.norm(pol), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", ["X", "O"])
def test_polarization_is_null_vector_of_dispersion_tensor(mode):
    """D(N) @ e ≈ 0: the polarization vector must lie in the null space of D."""
    n_perp, n_para, eps = _cold_setup(mode)
    pol = polarization.polarization(
        dielectric_tensor=eps,
        refractive_index_perp=n_perp,
        refractive_index_para=n_para,
        frequency=_FREQUENCY,
        cyclotron_frequency=_CYCLOTRON_FREQUENCY,
        mode=mode,
    )
    D = dispersion.dispersion_tensor_stix(
        refractive_index_perp=n_perp,
        refractive_index_para=n_para,
        dielectric_tensor=eps,
    )
    residual = D @ pol
    np.testing.assert_allclose(jnp.abs(residual), 0.0, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "fp_ratio, fc_ratio, handedness", [(0.4, 0.7, -1), (1.1, 1.2, 1)]
)
@pytest.mark.parametrize("angle", [0.0, 1e-9, 0.05])
@pytest.mark.parametrize("direction", [-1, 1])
def test_field_aligned_o_mode_polarization(
    fp_ratio, fc_ratio, handedness, angle, direction
):
    plasma_frequency = fp_ratio * _FREQUENCY
    cyclotron_frequency = fc_ratio * _FREQUENCY
    n = jnp.sqrt(
        dispersion.dispersion_cold(
            jnp.sin(angle),
            jnp.cos(angle),
            _FREQUENCY,
            cyclotron_frequency,
            plasma_frequency,
            "O",
        )
    )
    n_perp = n * jnp.sin(angle)
    n_para = direction * n * jnp.cos(angle)
    eps = dielectric_tensor.cold_dielectric_tensor(
        _FREQUENCY, plasma_frequency, cyclotron_frequency
    )
    pol = polarization.polarization(
        eps, n_perp, n_para, _FREQUENCY, cyclotron_frequency, "O"
    )
    D = dispersion.dispersion_tensor_stix(n_perp, n_para, eps)

    np.testing.assert_allclose(jnp.linalg.norm(pol), 1.0, atol=1e-12, rtol=0)
    if angle == 0.0:
        np.testing.assert_allclose(pol[1] / pol[0], handedness * 1j, atol=1e-12, rtol=0)
    np.testing.assert_allclose(D @ pol, 0.0, atol=1e-12)


def test_vacuum_o_mode_polarization_is_transverse():
    eps = dielectric_tensor.cold_dielectric_tensor(
        _FREQUENCY, 0.0, _CYCLOTRON_FREQUENCY
    )
    pol = polarization.polarization(
        eps, 0.0, 1.0, _FREQUENCY, _CYCLOTRON_FREQUENCY, "O"
    )
    np.testing.assert_allclose(jnp.linalg.norm(pol), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pol[2], 0.0, atol=1e-12)
