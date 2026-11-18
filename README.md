# Handling frozen particles

Parcels kernels for detecting and correcting numerical steps that would place a particle in a non-wet cell, during advection steps near the seabed or a coastline.

Several Copernicus Marine products provide velocity fields on three-dimensional A-grids, with missing values (NaNs) at non-wet (dry) nodes. To enable velocity interpolation in marine boundary cells, Parcels replaces these NaNs with zeros. This results in a zero interpolated velocity inside dry cells (cells whose eight corner nodes are non-wet).
Particles whose integration-step endpoints fall within these dry cells remain indefinitely frozen under advection. This should not normally happen, but in certain complex geometries, and particularly when boundary corrections to the velocity field (such as partial or free slip) are applied, RK advection kernels can produce endpoints in dry cells.
Our kernels detect these problematic endpoints before the displacement is applied and recalculate the RK step using smaller timesteps to find a valid endpoint in a marine cell.

A single **FreezeDetector** is shared by **RK2** and **RK4**. Separate handlers recalculate the step with the corresponding integrator. Use **HandleFrozenParticlesRK2** or **HandleFrozenParticlesRK4** to call the detector and matching handler together, or keep them separate for more flexibility.

## Files

| File | Purpose |
| --- | --- |
| `freeze_detector/freeze_detector.py` | Common `FreezeDetector` and cell classification |
| `freeze_handler/freeze_handler_rk2.py` | `FreezeHandler` for `AdvectionRK2_3D` |
| `freeze_handler/freeze_handler_rk4.py` | `FreezeHandler` for `AdvectionRK4_3D` |
| `Combined_Kernels_to_Handle_Frozen_Particles/handle_frozen_particles.py` | Combined `HandleFrozenParticlesRK2` and `HandleFrozenParticlesRK4` kernels |

Keep `freeze_detector/` and `freeze_handler/`, including their `__init__.py` files, next to your simulation script. To use the combined kernels, also copy `Combined_Kernels_to_Handle_Frozen_Particles/` alongside them. Alternatively, make their parent directory available on Python's import path. The combined kernels call the existing detector and handlers, so all three directories are needed for that form.

## Requirements

The kernels use the vectorized **Parcels v4** API. The tested environment uses Python **3.14.7** and Parcels **4.0.3.dev64**, at commit [`f9319788`](https://github.com/Parcels-code/Parcels/commit/f9319788f4d2d8b16342b3a33e4232ade8557448), with NumPy and xarray. Compatibility with other Parcels revisions has not been established.

### Field and timestep requirements

The current implementation requires:

- Three-dimensional velocity fields `U`, `V`, `W` and their `UVW` vector field on the same rectilinear A-grid, with one-dimensional, increasing longitude, latitude and depth coordinates.
- ⚠️ **A static binary mask defined at the velocity-grid nodes: `1` for wet and `0` for non-wet, without missing values** (e.g. the `mask` variable provided by Copernicus Marine datasets). You can look at the [Copernicus Marine Service mask-loading tutorial](tutorials/load_mask_copernicus_marine.md).
- Forward integration with a positive, finite timestep.

The mask must be an `xarray.DataArray` with dimensions named `depth`, `latitude` and `longitude`. Its coordinates must match `fieldset.U.grid` exactly, including any domain subset or buffer. A two-dimensional seabed-depth map or a mask containing one value per interpolation cell cannot be used in its place.

Make this array available as `fieldset.mask` before executing the kernels:

```python
fieldset.add_context("mask", mask)
```

Here, `mask` is the DataArray loaded from your model data; for example, `bathymetry["mask"]`. The detector checks it and builds the cell classification automatically on its first call. Keep the mask and grid unchanged afterwards.

## Usage

For module placement, mask setup and integration into an existing simulation, see [Use the freeze detector and handlers](tutorials/use_freeze_kernels.md).

Start with your existing `fieldset` and `pset`, and add the mask as shown above. Choose **one** of the following combinations, using your simulation's `runtime` and `dt`. Each combined kernel calls the detector first, then the matching handler. It does not replace the advection kernel. Field loading and particle creation follow the [Parcels user guide](https://docs.parcels-code.org/en/latest/user_guide/index.html).

### RK2

```python
import parcels

from Combined_Kernels_to_Handle_Frozen_Particles import HandleFrozenParticlesRK2

pset.execute(
    kernels=[
        parcels.kernels.AdvectionRK2_3D,
        HandleFrozenParticlesRK2,
    ],
    runtime=runtime,
    dt=dt,
)
```

### RK4

```python
import parcels

from Combined_Kernels_to_Handle_Frozen_Particles import HandleFrozenParticlesRK4

pset.execute(
    kernels=[
        parcels.kernels.AdvectionRK4_3D,
        HandleFrozenParticlesRK4,
    ],
    runtime=runtime,
    dt=dt,
)
```

### Separate detector and handler

The original kernels remain available. For example, the equivalent RK2 sequence is:

```python
from freeze_detector import FreezeDetector
from freeze_handler.freeze_handler_rk2 import FreezeHandler

kernels = [parcels.kernels.AdvectionRK2_3D, FreezeDetector, FreezeHandler]
```

For RK4, import the handler from `freeze_handler.freeze_handler_rk4` and use `AdvectionRK4_3D`. Pass this list to `pset.execute()` instead of the combined sequence. Use the separate form to record detections before correction, as in the ocean example, or use the detector with your own handling logic. Do not include both forms in the same sequence.

Both forms preserve the order **advection → detector → handler**. Place other displacement kernels, such as settling, wind or diffusion, after this sequence. The handler recalculates the native advection contribution; additional displacements applied afterwards are outside its scope.

No separate preparation function, diagnostic counters or additional particle variables are required. Retain the output settings and surface/domain recovery kernels appropriate to your simulation.

## How it works

The mask classifies cells by their eight corner nodes: **wet** (8/8), **mixed** (1–7/8), or **non-wet** (0/8).

1. **Detect.** After advection, the detector checks whether a particle starting in a mixed cell has a proposed endpoint in a 0/8 cell. It leaves the particle's position and displacement unchanged.
2. **Correct.** For flagged particles only, the handler retries the same time interval with the matching native RK integrator, starting with half the original timestep. Rejected trials are halved again; accepted substeps advance a temporary particle until the original interval is complete.
3. **Apply.** The handler replaces the flagged displacement only after completing the interval and checking that the endpoint, including rounding to the particle's storage precision, remains inside the grid in a cell with at least one wet node. Other particles and the simulation timestep are unchanged.

## Scope and limitations

- For computational efficiency, the detector targets **mixed-to-0/8 entries**. It does not recover particles already in a non-wet cell or diagnose every form of low mobility.
- Correction checks substep endpoints. It does not ensure that every internal RK evaluation or the path between endpoints remains in wet or mixed cells. Avoiding numerical freezing does not establish physical trajectory accuracy or prescribe a seabed boundary condition.
- The kernels retain the velocity interpolation method configured in your `FieldSet`. They do not select or modify the slip condition.
- Correction is bounded by 60 timestep halvings and 2,048 RK trials per flagged particle. If these limits are exhausted, temporal progress becomes unrepresentable, or the final rounded endpoint is invalid, the handler issues a `RuntimeWarning` and retains the **complete original displacement**. That particle can therefore still enter a 0/8 cell. Unexpected errors are raised rather than silently ignored.
- Surface recovery and treatment of particles leaving the domain remain part of the simulation. Grid exits are distinct from non-wet cells. Curvilinear, staggered, nested and periodically wrapped grids, and backward integration, are outside the current supported scope.

Detection checks proposed endpoints in each coordinate's storage precision. Correction uses float64 temporary particles and checks the final displacement in the original particle's storage precision. The included ocean example uses float64 coordinates and displacements; synthetic checks also cover float32 endpoint rounding.

## Run the tests

From the repository root, run the tests with `pytest` and the example's plotting and Parquet dependencies available. A reproducible environment is described in the [example guide](examples/README.md#reproduce-the-tested-environment):

```bash
python -m pytest tests/ -q
```

The tests use small synthetic fields and require no Copernicus credentials or data downloads. The 58 kernel cases in `tests/test_boundary_handling.py` and `tests/test_particle_precision.py` cover detection, grid exits, correction failure and particle-storage precision for RK2 and RK4. `tests/test_combined_kernels.py` checks that combined and separate execution agree, including failed corrections. Additional checks in `tests/test_example_rk4.py` cover the example's event recording and animation.

## Ocean simulation example

See [Near-bottom RK4 simulation and animation](examples/README.md) for a Copernicus Marine example using these kernels and a script that animates its trajectories and detector activations. The default example is a full six-month simulation; its results are not included in the repository.

## Contact

For questions, bug reports or suggestions, open an [issue in this repository](https://github.com/Parcels-code/handling_frozen_particles/issues). For bug reports, include your Parcels version, whether you use RK2 or RK4, the error message and a small example that reproduces the problem.

## Citation

If you use these kernels in your work, cite the [Handling frozen particles repository](https://github.com/Parcels-code/handling_frozen_particles) and specify the commit you used. Include the repository URL and commit identifier so readers can locate the same code.
