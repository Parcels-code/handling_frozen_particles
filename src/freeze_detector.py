"""Mixed-to-non-wet endpoint detector shared by RK2 and RK4."""

import numpy as np

import parcels
from parcels._core.index_search import LEFT_OUT_OF_BOUNDS, RIGHT_OUT_OF_BOUNDS

NON_WET, MIXED, WET, OUTSIDE = 0, 1, 2, 3
FreezeFlag = parcels.Variable("freeze_flag", dtype=np.bool_, initial=False, to_write=False)


def _freeze_flags(particles):
    """Return per-particle freeze flags or explain the required kernel order."""
    try:
        return particles.freeze_flag
    except (AttributeError, KeyError) as error:
        raise AttributeError(
            "FreezeHandler requires FreezeDetector to run first so it can add "
            "the 'freeze_flag' Variable to the ParticleSet"
        ) from error


def _mask_values(fieldset, velocity_grid):
    """Return static nodal mask data in Z-Y-X order from its Parcels Field."""
    try:
        mask_field = fieldset.mask
    except AttributeError as error:
        raise AttributeError("FieldSet must contain a parcels.Field named 'mask'") from error
    if not isinstance(mask_field, parcels.Field):
        raise TypeError("fieldset.mask must be a parcels.Field")

    mask_grid = mask_field.grid
    if mask_grid is not velocity_grid and (
        mask_grid.axes != velocity_grid.axes
        or not np.array_equal(mask_grid.depth, velocity_grid.depth)
        or not np.array_equal(mask_grid.lat, velocity_grid.lat)
        or not np.array_equal(mask_grid.lon, velocity_grid.lon)
    ):
        raise ValueError("mask grid differs from the velocity grid")

    data = mask_field.data
    shape = np.shape(data)
    if len(shape) != 4 or shape[0] != 1 or mask_field.time_interval is not None:
        raise ValueError("mask must be static and contain exactly one time level")
    expected_shape = (len(velocity_grid.depth), len(velocity_grid.lat), len(velocity_grid.lon))
    if shape[1:] != expected_shape:
        raise ValueError(f"mask data shape {shape[1:]} differs from velocity-grid nodes {expected_shape}")

    values = np.asarray(data)[0]
    if not np.all(np.isfinite(values)):
        raise ValueError("Static mask must not contain missing or non-finite values")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("Static mask must be binary (0/1)")
    return values.astype(np.uint8, copy=False)


def cell_types(fieldset, x, y, z):
    """Classify endpoints; OUTSIDE is separate from the non-wet cell category."""
    x, y, z = (np.atleast_1d(value) for value in (x, y, z))
    if not all(np.all(np.isfinite(value)) for value in (x, y, z)):
        raise ValueError("Non-finite endpoint")
    grid = fieldset.U.grid
    found = grid.search(z, y, x)
    indices = {axis: found[axis]["index"] for axis in grid.axes}
    if any(
        np.any((index < 0) & ~np.isin(index, [LEFT_OUT_OF_BOUNDS, RIGHT_OUT_OF_BOUNDS])) for index in indices.values()
    ):
        raise ValueError("Grid search failed while classifying an endpoint")
    inside = np.ones(x.shape, dtype=bool)
    for index in indices.values():
        inside &= index >= 0
    categories = np.full(x.shape, OUTSIDE, dtype=np.uint8)
    if np.any(inside):
        valid_indices = {axis: index[inside] for axis, index in indices.items()}
        categories[inside] = fieldset.freeze_cell_type[grid.ravel_index(valid_indices)]
    if np.any(categories == 255):
        raise ValueError("Endpoint does not identify a valid cell")
    return categories


def FreezeDetector(particles, fieldset):
    """Flag proposed mixed-to-non-wet entries without altering the trajectory.

    ``FreezeFlag`` is added to the ParticleSet on first use and reset for the
    received particle view at the beginning of every call.
    Requires fieldset.mask: a static parcels.Field on the velocity grid;
    1 = wet, 0 = non-wet at the grid nodes.
    The cell classification is built on first use and retained in the FieldSet.
    Keep the mask and grid unchanged for the lifetime of this classification.
    Grid exits and existing particle errors are left to the simulation.
    """
    try:
        freeze_flag = particles.freeze_flag
    except (AttributeError, KeyError):
        particles.add_variable(FreezeFlag)
        freeze_flag = particles.freeze_flag
    freeze_flag[:] = False

    grid = fieldset.U.grid
    if not hasattr(fieldset, "freeze_cell_type"):
        mask = _mask_values(fieldset, grid)

        # Sum the eight corner-node mask values for each cell.
        wet_count = (
            mask[:-1, :-1, :-1]
            + mask[:-1, :-1, 1:]
            + mask[:-1, 1:, :-1]
            + mask[:-1, 1:, 1:]
            + mask[1:, :-1, :-1]
            + mask[1:, :-1, 1:]
            + mask[1:, 1:, :-1]
            + mask[1:, 1:, 1:]
        )

        # Store a category, not the wet-node count.
        category = np.full(wet_count.shape, MIXED, dtype=np.uint8)
        category[wet_count == 0] = NON_WET
        category[wet_count == 8] = WET

        # Match the existing ei numbering without changing the grid.
        order = tuple({"Z": 0, "Y": 1, "X": 2}[axis] for axis in grid.axes)
        category = category.transpose(order)
        shape = tuple(grid.get_axis_dim(axis) for axis in grid.axes)
        table = np.full(shape, 255, dtype=np.uint8)
        table[tuple(slice(size) for size in category.shape)] = category
        fieldset.freeze_cell_type = table.ravel()

    # Advection/recovery proposed dx/dy/dz; x/y/z still hold the starting position.
    cell_type = fieldset.freeze_cell_type

    # 1. Select particle-array indices; leave error states to recovery kernels.
    selected = np.flatnonzero(particles.state == parcels.StatusCode.Success)

    if selected.size == 0:
        return

    # 2. Locate starting cells without modifying advection or sampling velocities.
    positions = [getattr(particles, axis)[selected] for axis in "zyx"]
    if not all(np.all(np.isfinite(value)) for value in positions):
        raise ValueError("Non-finite starting position")
    found = grid.search(*positions)
    source = {axis: found[axis]["index"] for axis in grid.axes}
    if any(
        np.any((index < 0) & ~np.isin(index, [LEFT_OUT_OF_BOUNDS, RIGHT_OUT_OF_BOUNDS])) for index in source.values()
    ):
        raise ValueError("Grid search failed while locating starting cells")
    inside = np.ones(selected.size, dtype=bool)
    for index in source.values():
        inside &= index >= 0
    selected = selected[inside]
    if selected.size == 0:
        return
    source = {axis: index[inside] for axis, index in source.items()}

    initial_cells = grid.ravel_index(source)
    mixed = cell_type[initial_cells] == MIXED
    selected = selected[mixed]
    if selected.size == 0:
        return

    # 3. Retain mixed-cell indices and compute endpoints without moving particles.
    source = {axis: index[mixed] for axis, index in source.items()}
    # Match the coordinate precision used by the actual Parcels position update.
    position = np.asarray(particles.x[selected])
    x_end = (position + particles.dx[selected]).astype(position.dtype, copy=False)
    position = np.asarray(particles.y[selected])
    y_end = (position + particles.dy[selected]).astype(position.dtype, copy=False)
    position = np.asarray(particles.z[selected])
    z_end = (position + particles.dz[selected]).astype(position.dtype, copy=False)

    # 4. Compare endpoints with the six bounds of their starting cells.
    cell_changed = np.zeros(selected.size, dtype=bool)
    for axis, coordinates, endpoint in (
        ("X", grid.lon, x_end),
        ("Y", grid.lat, y_end),
        ("Z", grid.depth, z_end),
    ):
        index = source[axis]
        lower, upper = coordinates[index], coordinates[index + 1]
        # An internal lower face belongs to the preceding cell in Parcels.
        below = (endpoint < lower) | ((index > 0) & (endpoint == lower))
        cell_changed |= below | (endpoint > upper)

    if not np.any(cell_changed):
        return

    # 5. Classify changed-cell endpoints; grid exits belong to boundary recovery.
    selected = selected[cell_changed]
    destination_type = cell_types(fieldset, x_end[cell_changed], y_end[cell_changed], z_end[cell_changed])
    selected = selected[destination_type == NON_WET]

    # 6. Mark only these particles for the correction kernel.
    freeze_flag[selected] = True
