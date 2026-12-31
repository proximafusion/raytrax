"""Point-by-point comparison of two traced rays."""

import numpy as np

from raytrax.types import TraceResult, TracerSettings

FINE_STEPS = TracerSettings(
    relative_tolerance=1e-7, absolute_tolerance=1e-9, max_step_size=0.005
)
"""Steps small enough that linear interpolation between them does not show."""


def path_differences(
    actual: TraceResult, expected: TraceResult, turn: np.ndarray | None = None
) -> dict[str, float]:
    """Largest differences between two rays at equal arc lengths in the plasma.

    Args:
        actual: Ray to check.
        expected: Reference ray.
        turn: Rotation taking the reference ray's frame to that of `actual`.

    Returns:
        Largest difference of position in m, |B| in T, rho and optical depth.
    """
    turn = np.eye(3) if turn is None else turn
    a, e = actual.trimmed().beam_profile, expected.trimmed().beam_profile
    # The adaptive solver need not step at the same arc lengths in both.
    s = np.asarray(e.arc_length)
    s = s[s <= float(a.arc_length[-1])]
    # Outside the plasma B drops to zero at the edge of the field grid, whose extent
    # is not the same for the two rays.
    rho = np.interp(s, np.asarray(e.arc_length), e.normalized_effective_radius)
    s = s[rho < 1]

    def at_s(profile, values):
        return np.interp(s, np.asarray(profile.arc_length), np.asarray(values))

    position = np.asarray(a.position) @ turn  # rotates back: turn^T applied
    position_error = np.stack(
        [
            at_s(a, position[:, i]) - at_s(e, np.asarray(e.position)[:, i])
            for i in range(3)
        ]
    )
    return {
        "length": abs(float(a.arc_length[-1] - e.arc_length[-1])),
        "position": np.linalg.norm(position_error, axis=0).max(),
        "B": np.abs(
            at_s(a, np.linalg.norm(a.magnetic_field, axis=1))
            - at_s(e, np.linalg.norm(e.magnetic_field, axis=1))
        ).max(),
        "rho": np.abs(
            at_s(a, a.normalized_effective_radius)
            - at_s(e, e.normalized_effective_radius)
        ).max(),
        "optical_depth": np.abs(
            at_s(a, a.optical_depth) - at_s(e, e.optical_depth)
        ).max(),
    }
