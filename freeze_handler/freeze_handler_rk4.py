"""Native RK4 time halving with bounded retries for dry endpoints and grid exits."""

import warnings

import numpy as np
import parcels
from parcels._core.particle import get_default_particle

from freeze_detector.freeze_detector import NON_WET, OUTSIDE, cell_types

# Numerical work limits, not accuracy tolerances or physical boundary rules.
MAX_HALVINGS = 60
MAX_RK4_TRIALS = 2048


class UnresolvedStep(RuntimeError):
    """A corrected interval cannot be completed without accepting a dry endpoint."""


class CorrectionExhausted(UnresolvedStep):
    """A work/progress limit permits the agreed fallback to the original step."""


def FreezeHandler(particles, fieldset):
    """Replace flagged displacements after endpoint-checked RK4 time halving.

    Retry reported spatial exits and dry/outside endpoints within the work limits.
    If correction is exhausted, warn and retain the complete original step.
    No boundary recovery or particle deletion is imposed on the simulation.
    """
    selected = fieldset.freeze_flagged_indices
    if not selected.size:
        return

    # Read each particle array once, then retain only the flagged entries.
    positions = [
        np.asarray(getattr(particles, axis))[selected] for axis in "xyz"
    ]
    position_dtypes = [values.dtype for values in positions]
    positions = np.column_stack(positions)
    displacement_dtypes = [
        np.asarray(getattr(particles, "d" + axis)[:1]).dtype for axis in "xyz"
    ]
    times = np.asarray(particles.t)[selected]
    timesteps = np.asarray(particles.dt)[selected]
    particle_ids = np.asarray(particles.particle_id)[selected]
    corrected_indices = []
    displacements = []

    try:
        for offset, index in enumerate(selected):
            start = positions[offset]
            time = float(times[offset])
            dt = float(timesteps[offset])
            deadline = time + dt

            try:
                if not np.isfinite(dt) or dt <= 0.0 or not np.isfinite(deadline):
                    raise UnresolvedStep("Correction requires a positive finite timestep")

                # A separate one-particle set isolates positions, time, errors and ei.
                trial = parcels.ParticleSet(
                    fieldset=fieldset, pclass=get_default_particle(np.float64),
                    x=[start[0]], y=[start[1]], z=[start[2]],
                )
                trial.t[:] = time
                h = dt / 2.0  # The detector has already rejected the full interval.
                halvings = 1

                for attempt in range(MAX_RK4_TRIALS):
                    time = float(trial.t[0])
                    h = min(h, deadline - time)
                    next_time = time + h
                    if not time < next_time <= deadline:
                        raise CorrectionExhausted("No representable temporal progress")

                    trial.dt[:] = h
                    trial.dx[:] = trial.dy[:] = trial.dz[:] = 0.0
                    trial.state[:] = parcels.StatusCode.Success
                    parcels.kernels.AdvectionRK4_3D(trial, fieldset)
                    state = trial.state[0]
                    outside = state in (parcels.StatusCode.ErrorOutOfBounds,
                                        parcels.StatusCode.ErrorThroughSurface)
                    if not outside and state != parcels.StatusCode.Success:
                        raise UnresolvedStep("Parcels interpolation failed during correction")

                    endpoint = np.array([getattr(trial, axis)[0] + getattr(trial, "d" + axis)[0]
                                         for axis in "xyz"])
                    if outside or np.any(np.isin(
                            cell_types(fieldset, *endpoint), [NON_WET, OUTSIDE])):
                        if halvings >= MAX_HALVINGS:
                            raise CorrectionExhausted("Time-halving budget exhausted")
                        h /= 2.0
                        halvings += 1
                        continue

                    # Commit only to the temporary particle; retain h for the remainder.
                    trial.x[:], trial.y[:], trial.z[:] = endpoint
                    trial.t[:] = next_time
                    if next_time >= deadline:
                        break
                else:
                    raise CorrectionExhausted("RK4 trial budget exhausted")

                # Match displacement storage, then coordinate addition and storage.
                displacement = [dtype.type(value) for value, dtype in
                                zip(endpoint - start, displacement_dtypes)]
                stored_endpoint = [dtype.type(dtype.type(value) + delta)
                                   for value, delta, dtype in
                                   zip(start, displacement, position_dtypes)]
                if np.any(np.isin(cell_types(fieldset, *stored_endpoint),
                                 [NON_WET, OUTSIDE])):
                    raise CorrectionExhausted("Rounded final endpoint is dry or outside the grid")
                corrected_indices.append(index)
                displacements.append(displacement)
            except CorrectionExhausted as error:
                warnings.warn(
                    f"FreezeHandler RK4: correction failed for particle "
                    f"{int(particle_ids[offset])}: {error}. "
                    "Original displacement retained.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    finally:
        # Preserve completed corrections even if a later particle raises an error.
        if corrected_indices:
            particles.dx[corrected_indices], particles.dy[corrected_indices], particles.dz[corrected_indices] = (
                np.asarray(displacements).T
            )
