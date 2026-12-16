"""Public data types for the raytrax API: beam inputs, trace outputs, and shared utilities."""

import warnings
from dataclasses import dataclass, fields, replace
from dataclasses import field as dataclass_field
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

ScalarFloat = float | jt.Float[jax.Array, " "]
T = TypeVar("T", bound="SafetensorsMixin")


class SafetensorsMixin:
    """Mixin for dataclasses to add safetensors save/load functionality."""

    def save(self, path: str) -> None:
        """Save dataclass to a safetensors file.

        Args:
            path: Path to save to (should end in .safetensors)
        """

        # Separate arrays from scalars
        tensors = {}
        metadata = {}

        for field in fields(self):  # type: ignore[arg-type]
            value = getattr(self, field.name)
            if isinstance(value, jax.Array):
                # Convert JAX arrays to numpy (zero-copy on CPU)
                tensors[field.name] = np.asarray(value)
            else:
                # Store scalars as metadata strings
                metadata[field.name] = str(value)

        save_file(tensors, path, metadata=metadata)

    @classmethod
    def load(cls: type[T], path: str) -> T:
        """Load dataclass from a safetensors file.

        Args:
            path: Path to the safetensors file to load

        Returns:
            Loaded instance of the dataclass
        """

        # Load tensors and metadata
        tensors = load_file(path)

        with safe_open(path, framework="numpy") as f:
            metadata = f.metadata() or {}

        # Reconstruct all fields
        field_values: dict[str, Any] = {}
        for field in fields(cls):  # type: ignore[arg-type]
            if field.name in tensors:
                # It's an array - convert back to JAX
                field_values[field.name] = jnp.array(tensors[field.name])
            elif field.name in metadata:
                # It's a scalar - parse back from string
                value_str = metadata[field.name]
                if isinstance(field.type, str):
                    raise TypeError(
                        f"Cannot restore {cls.__name__}.{field.name}: its annotation is the "
                        f"string {field.type!r}. Classes using SafetensorsMixin must not "
                        "use `from __future__ import annotations`."
                    )
                if field.type is int:
                    field_values[field.name] = int(value_str)
                elif field.type is bool:
                    field_values[field.name] = value_str == "True"
                else:
                    field_values[field.name] = value_str

        return cls(**field_values)


@jax.tree_util.register_dataclass
@dataclass
class Beam:
    """Beam parameter inputs for tracing."""

    position: jt.Float[jax.Array, "3"]
    """The starting position of the beam in cartesian coordinates."""

    direction: jt.Float[jax.Array, "3"]
    """The starting direction of the beam in cartesian coordinates. `trace` scales it
    to a unit vector, the refractive index vector N = ck/ω of a wave in vacuum; its
    length has no effect. The beam has to start in vacuum, see
    `TraceResult.launched_on_hamiltonian`."""

    frequency: jt.Float[jax.Array, ""]
    """The frequency of the beam in Hz (not GHz!)."""

    mode: Literal["X", "O"] = dataclass_field(metadata={"static": True})
    """The polarization mode of the beam, either `"X"` for extraordinary or `"O"` for ordinary mode."""

    power: float
    """The initial power of the beam in W (not MW!)."""

    max_harmonic: int = dataclass_field(default=2, metadata={"static": True})
    """Highest cyclotron harmonic included in the absorption calculation.
    Controls both the KO-tensor FLR order and the number of resonance integrals
    evaluated. Increase to 3 for 3rd-harmonic scenarios, etc. Defaults to 2."""


@jax.tree_util.register_dataclass
@dataclass
class BeamProfile:
    """Beam profile in real space resulting from tracing.

    `trace` returns arrays of fixed length `TracerSettings.max_steps + 1`, so that
    it works under `jax.jit`, `jax.vmap` and `jax.grad`. Only the entries where
    `valid` is set belong to the ray; the rest is padding, which is NaN, except in
    `linear_power_density`, where it is 0. `TraceResult.trimmed` removes the padding.

    Under `jax.grad`, replace the padding before computing with it, e.g.
    `jnp.where(profile.valid, profile.arc_length, 0.0)`, not only afterwards:
    the derivative of an expression at a NaN entry is NaN, and masking the result
    multiplies it by zero, which keeps it NaN.
    """

    position: jt.Float[jax.Array, "npoints 3"]
    """The position of the beam in cartesian coordinates."""

    arc_length: jt.Float[jax.Array, " npoints"]
    """The arc length along the beam."""

    refractive_index: jt.Float[jax.Array, "npoints 3"]
    """The refractive index vector at each point along the beam."""

    optical_depth: jt.Float[jax.Array, " npoints"]
    """The optical depth along the beam."""

    absorption_coefficient: jt.Float[jax.Array, " npoints"]
    """The absorption coefficient along the beam."""

    electron_density: jt.Float[jax.Array, " npoints"]
    """The electron density along the beam in units of $10^{20}$ m$^{-3}."""

    electron_temperature: jt.Float[jax.Array, " npoints"]
    """The electron temperature along the beam in keV."""

    magnetic_field: jt.Float[jax.Array, "npoints 3"]
    """The magnetic field vector along the beam in T."""

    normalized_effective_radius: jt.Float[jax.Array, " npoints"]
    r"""The normalized effective minor radius $\rho$ along the beam."""

    linear_power_density: jt.Float[jax.Array, " npoints"]
    """The linear power density along the beam."""

    valid: jt.Bool[jax.Array, " npoints"]
    """Whether each entry belongs to the ray. The valid entries come first."""


@jax.tree_util.register_dataclass
@dataclass
class RadialProfile:
    """Beam profile in radial coordinates."""

    rho: jt.Float[jax.Array, " npoints"]
    """The normalized effective minor radius."""

    volumetric_power_density: jt.Float[jax.Array, " npoints"]
    """The volumetric power density in W/m³."""


@jax.tree_util.register_dataclass
@dataclass
class TraceResult:
    """The result of a ray tracing calculation."""

    beam_profile: BeamProfile
    """The traced beam profile in real space."""

    radial_profile: RadialProfile
    """The radial deposition profile."""

    absorbed_power: jt.Float[jax.Array, ""]
    """Total power absorbed by the plasma in W."""

    absorbed_power_fraction: jt.Float[jax.Array, ""]
    """Fraction of input beam power absorbed by the plasma, i.e. $1 - e^{-\\tau}$."""

    optical_depth: jt.Float[jax.Array, ""]
    r"""Total optical depth $\tau$ accumulated along the ray."""

    deposition_rho_mean: jt.Float[jax.Array, ""]
    r"""Power-weighted mean normalised radius $\langle\rho\rangle$ of the deposition; NaN if no power is deposited."""

    deposition_rho_std: jt.Float[jax.Array, ""]
    r"""Power-weighted standard deviation of $\rho$ of the deposition; NaN if no power is deposited."""

    incomplete: jt.Bool[jax.Array, ""]
    """Whether the ODE solve stopped before the ray left the plasma or was absorbed:
    it ran out of steps (`TracerSettings.max_steps`), reached
    `TracerSettings.max_arc_length`, was stopped at a resonance (see
    `stopped_at_resonance`), or the solver failed. If set, the absorbed power may be
    underestimated."""

    stopped_at_resonance: jt.Bool[jax.Array, ""]
    r"""Whether the ray was stopped at a resonance of the cold dispersion relation,
    where $1 - X - Y^2 \to 0$ on the slow X mode (the upper-hybrid layer for
    perpendicular propagation) and $n_\perp$ diverges. The ray ends where
    $n_\perp$ reaches `TracerSettings.max_refractive_index_perp`. The power it still carries there is not followed: in a
    warm plasma it goes into the electron Bernstein wave, which the cold dispersion
    relation does not describe. It is not counted as absorbed, and `incomplete` is
    set."""

    launched_on_hamiltonian: jt.Bool[jax.Array, ""]
    """Whether the beam starts on the dispersion surface: the ray-tracing Hamiltonian
    H at `Beam.position`, for the unit vector along `Beam.direction`, is zero to
    1e-6. That is the case for a launch from vacuum, the only one supported. H is
    conserved along the ray, so a ray for which this is not set stays off the
    dispersion surface."""

    ran_out_of_steps: jt.Bool[jax.Array, ""]
    """Whether the ODE solve used up `TracerSettings.max_steps`; `incomplete` is
    then set."""

    reached_max_arc_length: jt.Bool[jax.Array, ""]
    """Whether the ray was stopped at `TracerSettings.max_arc_length`; `incomplete`
    is then set."""

    def trimmed(self) -> "TraceResult":
        """Return this result with the padding removed from `beam_profile`.

        This runs on the host, so it cannot be used under `jax.jit`, `jax.vmap` or
        `jax.grad`, and it only takes the result of a single trace.

        Warns:
            RuntimeWarning: If the solve stopped before the ray left the plasma or
                was absorbed (`incomplete`), or the beam does not start in vacuum
                (`launched_on_hamiltonian` not set).
        """
        valid = np.asarray(self.beam_profile.valid)
        if valid.ndim != 1:
            raise ValueError(
                "trimmed() takes the result of a single trace, but beam_profile.valid "
                f"has shape {valid.shape}."
            )
        n = int(valid.sum())
        # Slice on the host: eager JAX slicing to a new length n compiles a program per
        # op and length, so every new trajectory length would recompile.
        profile = jax.tree.map(
            lambda x: jnp.asarray(np.asarray(x)[:n]), self.beam_profile
        )

        if not bool(self.launched_on_hamiltonian):
            warnings.warn(
                "The beam does not start in vacuum: the ray-tracing Hamiltonian at "
                "Beam.position is not zero. Only a launch from vacuum is supported; "
                "this ray is traced off the dispersion surface.",
                RuntimeWarning,
                stacklevel=2,
            )
        if bool(self.incomplete):
            if bool(self.stopped_at_resonance):
                cause = (
                    "stopped the ray at a resonance of the cold dispersion relation "
                    "(upper-hybrid layer, where n_perp reached "
                    "TracerSettings.max_refractive_index_perp)"
                )
            elif bool(self.ran_out_of_steps):
                cause = f"ran out of steps (TracerSettings.max_steps={valid.size - 1})"
            elif bool(self.reached_max_arc_length):
                cause = "reached TracerSettings.max_arc_length"
            else:
                cause = "failed (e.g. a non-finite state)"
            s_end = float(profile.arc_length[-1])
            warnings.warn(
                f"The ODE solver {cause} at arc length {s_end:.3g} m, before the ray "
                "left the plasma or was absorbed, so the absorbed power may be "
                "underestimated.",
                RuntimeWarning,
                stacklevel=2,
            )
        return replace(self, beam_profile=profile)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TracerSettings:
    """Settings for the ray tracing ODE solver.

    All float fields are JAX-traceable (changing them does **not** trigger
    recompilation). ``max_steps`` is static because it sizes the output buffers,
    so changing it triggers a recompilation.
    """

    relative_tolerance: float = 1e-4
    """Relative tolerance of the adaptive step-size controller."""

    absolute_tolerance: float = 1e-6
    """Absolute tolerance of the adaptive step-size controller."""

    max_step_size: float = 0.05
    """Maximum ODE step size in metres (arc length). Decreasing this improves
    accuracy at the cost of more steps. In vacuum the error estimate is zero, so this
    cap also keeps the solver from stepping over the plasma."""

    max_arc_length: float = 20.0
    """Arc length in metres at which a ray that has not left the plasma or been
    absorbed is stopped; `TraceResult.incomplete` is then set."""

    max_refractive_index_perp: float = 10.0
    r"""Perpendicular refractive index $n_\perp$ at which a ray that runs into a
    resonance of the cold dispersion relation (the upper-hybrid layer) is stopped;
    `TraceResult.stopped_at_resonance` and `TraceResult.incomplete` are then set.
    Rays that do not approach a resonance stay at $n_\perp$ of order one. With the
    default the ray ends where $X + Y^2 - 1 = X (1 - X) / 100$ for perpendicular
    propagation."""

    dispersion_error_weight: float = 30.0
    r"""Weight of the change of the Hamiltonian $H$ over a step in the step-size error
    estimate, measured as the relative frequency mismatch $\delta\omega/\omega$ it
    amounts to. $H$ is conserved along exact rays, so a change of $H$ signals a step
    that jumped over structure the Runge-Kutta stages missed, e.g. the density ramp at
    the plasma edge. Zero disables it."""

    max_steps: int = dataclass_field(default=4096, metadata={"static": True})
    """Maximum number of ODE steps. Sizes the padded output buffers
    (`max_steps + 1` entries), so changing it triggers a recompilation. If the
    budget runs out before the ray terminates, `TraceResult.incomplete` is set;
    raise it when using a small `max_step_size` or tight tolerances. Under
    `jax.grad` the reverse pass keeps the solver state of every step, 0.7 kB each."""


@jax.tree_util.register_dataclass
@dataclass
class RadialProfiles:
    r"""Radial profiles of electron density and temperature.

    Defines the plasma parameters (electron density, temperature) as functions of the
    normalized effective radius $\rho$.
    """

    rho: jt.Float[jax.Array, " nrho"]
    """The normalized effective minor radius grid."""

    electron_density: jt.Float[jax.Array, " nrho"]
    """The electron density profile in units of $10^{20}$ m$^{-3}$."""

    electron_temperature: jt.Float[jax.Array, " nrho"]
    """The electron temperature profile in keV."""

    def with_zero_density_at_boundary(
        self, boundary_layer_width: float
    ) -> "RadialProfiles":
        r"""Return a copy with the electron density tapered to zero near the LCFS.

        Applies a cosine taper to `electron_density` over the outermost
        ``boundary_layer_width`` fraction of the minor radius.  The taper multiplies
        the profile by

        $$w(\rho) = \frac{1}{2}\left[1 + \cos\!\left(
            \pi\,\frac{\rho^2 - \rho_1^2}{\rho_{\max}^2 - \rho_1^2}
        \right)\right], \quad \rho_1 \le \rho \le \rho_{\max},$$

        where $\rho_1 = \rho_{\max} - \text{boundary\_layer\_width}$
        (in $s = \rho^2$ space).

        Args:
            boundary_layer_width: Width of the taper in $\rho$ units
                (fraction of the minor radius).  Must satisfy
                ``0 < boundary_layer_width <= rho_max``.

        Returns:
            A new `RadialProfiles` with tapered `electron_density`
            and the same `rho` and `electron_temperature`.
        """
        rho_max = float(jnp.max(self.rho))
        if rho_max <= 0.0:
            raise ValueError(f"rho_max must be positive, got {rho_max!r}.")
        if not (0.0 < boundary_layer_width <= rho_max):
            raise ValueError(
                f"boundary_layer_width must be in (0, rho_max={rho_max!r}], "
                f"got {boundary_layer_width!r}."
            )
        s2 = rho_max**2
        s1 = (rho_max - boundary_layer_width) ** 2
        s = self.rho**2
        weight = jnp.where(
            s <= s1,
            1.0,
            jnp.where(
                s >= s2,
                0.0,
                0.5 * (1.0 + jnp.cos(jnp.pi * (s - s1) / (s2 - s1))),
            ),
        )
        return RadialProfiles(
            rho=self.rho,
            electron_density=self.electron_density * weight,
            electron_temperature=self.electron_temperature,
        )
