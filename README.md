# Handling frozen particles

Parcels kernels for detecting and correcting numerical steps that would place a particle in a non-wet cell, during advection steps near the seabed or a coastline.

**How can interactions with dry boundaries cause particles to become numerically frozen?**

Several Copernicus Marine products provide velocity fields on three-dimensional A-grids, with missing velocity values (NaNs) at non-wet (dry) nodes. To enable velocity interpolation in marine boundary cells, Parcels replaces these NaNs with zeros. This results in a zero interpolated velocity inside dry cells (cells whose eight corner nodes are non-wet).
A particle whose integration-step endpoint falls within a dry cell remains indefinitely frozen under advection. This should not normally happen, but in certain complex geometries, and particularly when boundary corrections to the velocity field (such as partial or free slip) are applied, RK advection kernels can produce endpoints in dry cells, causing a frozen particle.

![Top view of an example particle becoming numerically frozen at a marine/dry-cell boundary](examples/numerical_freezing.gif)

During an RK advection step, velocity is sampled at **internal** evaluation points, constructed from provisional displacements. When one or more of these evaluation points fall in a neighbouring marine cell - where a different set of wet nodes changes the **interpolated velocity** and any cell-dependent **partial- or free-slip correction** also changes - the **resulting sampled velocity can contain a much stronger component normal to the adjacent dry cell** (in the animation, this occurs at the third position shown, just above the boundary with the next marine cell in the direction of travel). When this contribution is included in the weighted RK velocity calculation, it can push the proposed endpoint into a dry cell, producing the rightward displacement shown in the animation, after which the particle freezes in the dry cell 41 m south of the dry cell’s northern boundary. Remember that the internal evaluation points of RK are velocity-sampling locations, not positions sequentially occupied by the particle (and not shown here).
Numerical freezing is more common when partial- or free-slip corrections are applied, because of the resulting large tangential velocities along wet–dry boundaries. Freeze events of this type occur often near grid-cell corners (as shown in the animation) where the velocity field beyond the corner is directed towards an adjacent dry cell.

After the native advection kernel has calculated `dx`, `dy` and `dz` for the ParticleSet, but before Parcels applies these displacements to each particle of the ParticleSet, the **FreezeDetector** identifies the particles that may require an endpoint check: it considers only particles whose Parcels state is `Success` and whose current cell is mixed (these are the particles next to wet-dry boundaries, where freezing can occur). For these selected particles, the detector reconstructs the proposed endpoint from the current coordinates and the displacement calculated by the advection kernel. Particles whose endpoint remains within the bounds of their starting cell require no further classification; on the other hand, if the endpoint crosses into another cell, the detector determines the destination-cell type from the static wet/non-wet mask. A particle is flagged only when its proposed endpoint lies in a dry cell. This staged selection is adopted because it keeps the computational cost low, by restricting the more expensive endpoint classification to the smallest possible subset of particles.
The detector does not modify the particle coordinates or the proposed displacement, and it does not inspect the internal RK evaluation points. It only classifies the final endpoint proposed by the native advection kernel. The resulting variable `freeze_flag` is then read by the corresponding FreezeHandler.

The corresponding **FreezeHandler** operates only on particles flagged by the detector. For each flagged particle, it recalculates the same physical time interval using the native RK2 or RK4 scheme associated with that handler, initially dividing the original timestep in half.
Each recalculated substep is checked before it is accepted: if its endpoint lies in a dry cell or outside the grid, the substep is further halved and retried from the last valid position; if the endpoint is valid, the temporary particle advances to that position and the handler continues integrating the remaining part of the original time interval. Once the full interval has been completed, the accumulated displacement replaces the "unsafe" displacement originally proposed by the native advection kernel. If the correction cannot be completed within the defined retry limits, the handler emits a warning and retains the original displacement (the particle just enters the dry cell and becomes frozen). Since this more expensive recalculation is performed only for particles flagged by the detector, its computational cost remains limited to the small subset of steps that would otherwise end in a dry cell.

A single **FreezeDetector** is shared by **RK2** and **RK4**. Separate handlers recalculate the step with the corresponding integrator. Use **HandleFrozenParticlesRK2** or **HandleFrozenParticlesRK4** to call both the detector and matching handler together, or keep them separate (**FreezeDetector** + **FreezeHandler**) for more flexibility. See [Use the freeze detector and handlers](tutorials/use_freeze_kernels.md) for more information.

## Files

| File | Purpose |
| --- | --- |
| `src/freeze_detector.py` | Common `FreezeDetector`, reusable `FreezeFlag` declaration and cell classification |
| `src/freeze_handler_rk2.py` | `FreezeHandler` for `AdvectionRK2_3D` |
| `src/freeze_handler_rk4.py` | `FreezeHandler` for `AdvectionRK4_3D` |
| `src/handle_frozen_particles.py` | Combined `HandleFrozenParticlesRK2` and `HandleFrozenParticlesRK4` kernels |

Keep the complete `src/` directory, including `__init__.py`, next to your simulation script. Alternatively, make its parent directory available on Python's import path. This directory provides both the combined and separate kernels.

## Requirements

The kernels use the vectorized **Parcels v4** API, with NumPy and xarray. The Pixi configuration installs Parcels **4.0.3 or newer** from conda-forge; `pixi.lock` records the exact resolved package versions. The kernel tests were last verified on 25 November 2026 with Python **3.14.7** and Parcels **4.0.3**.

### Required inputs and 2 setup steps

The current implementation requires:

- Three-dimensional velocity fields `U`, `V`, `W` and their `UVW` vector field on the same rectilinear A-grid, with one-dimensional, increasing longitude, latitude and depth coordinates.
- ⚠️ **A static binary mask defined at the velocity-grid nodes: `1` for wet and `0` for non-wet, without missing values** (e.g. the `mask` variable provided by Copernicus Marine datasets). You can look at the [Copernicus Marine Service mask-loading tutorial](tutorials/load_mask_copernicus_marine.md).
- A particle class containing the supplied boolean `FreezeFlag` variable.
- Forward integration with a positive, finite timestep.

Apart from adding the appropriate detector and handler to `pset.execute()`, integrating the kernels requires only the following two setup steps.

#### 1️⃣ Add `mask` when constructing the `FieldSet`

Before constructing the `FieldSet`, validate the source mask and include it as a scalar field named `mask` on the velocity grid. With Copernicus Marine data, pass the mask in the same SGRID conversion as the velocity components:

```python
sgrid = parcels.convert.copernicusmarine_to_sgrid(
    fields={"U": uo, "V": vo, "W": wo, "mask": mask}
)
fieldset = parcels.FieldSet.from_sgrid_conventions(sgrid)
```

Here, `mask` is the three-dimensional nodal `xarray.DataArray` loaded from the model data; `uo`, `vo` and `wo` are the velocity DataArrays. The conversion creates `fieldset.mask` as a static `parcels.Field` sharing the velocity grid. Its depth, latitude and longitude coordinates must match those of the velocity fields exactly, including any domain subset or buffer. A two-dimensional seabed-depth map or a mask containing one value per interpolation cell cannot be used in its place. The detector checks the field and builds the cell classification automatically on its first call. Keep the mask and grid unchanged afterwards.

#### 2️⃣ Add `FreezeFlag` before creating the `ParticleSet`

Before creating the `ParticleSet`, add `FreezeFlag` to the particle class used by your simulation:

```python
import parcels

from src import FreezeFlag

pclass = parcels.Particle.add_variable(FreezeFlag)
pset = parcels.ParticleSet(
    fieldset=fieldset,
    pclass=pclass,
    x=particle_longitudes,
    y=particle_latitudes,
    z=particle_depths,
)
```

If your simulation already defines a custom particle class, call `add_variable(FreezeFlag)` on that class instead. The detector resets and updates the boolean array automatically; users should not change it during execution. The variable uses `to_write=False`, so it does not add a diagnostic column to particle output files.

## Usage

**For module placement, mask setup and integration into an existing simulation, see [Use the freeze detector and handlers](tutorials/use_freeze_kernels.md).**

Start with your existing `fieldset` and create `pset` with `FreezeFlag` as shown above. Choose **one** of the following combinations, using your simulation's `runtime` and `dt`. Each combined kernel calls the detector first, then the matching handler. It does not replace the advection kernel. Field loading and particle creation follow the [Parcels user guide](https://docs.parcels-code.org/en/latest/user_guide/index.html).

### RK2

```python
import parcels

from src import HandleFrozenParticlesRK2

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

from src import HandleFrozenParticlesRK4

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
from src import FreezeDetector
from src.freeze_handler_rk2 import FreezeHandler

kernels = [parcels.kernels.AdvectionRK2_3D, FreezeDetector, FreezeHandler]
```

For RK4, import the handler from `src.freeze_handler_rk4` and use `AdvectionRK4_3D`. Pass this list to `pset.execute()` instead of the combined sequence. Use the separate form to record detections before correction, as in the ocean example, or use the detector with your own handling logic. Do not include both forms in the same sequence.

Both forms preserve the order **advection → detector → handler**. **Place other displacement kernels, such as settling, wind or diffusion, after this sequence.** The handler recalculates the native advection contribution; additional displacements applied afterwards are outside its scope.

## How it works

The variable mask classifies cells by their eight corner nodes: **wet** (8/8), **mixed** (1–7/8), or **non-wet** (0/8).

1. **Detect.** After advection, the detector checks whether a particle starting in a mixed cell has a proposed endpoint in a 0/8 cell (dry cell). It leaves the particle's position and displacement unchanged.
2. **Correct.** For particles flagged by the detector only, the handler retries the same time interval with the matching native RK integrator, starting with half the original timestep. Rejected trials are halved again; accepted substeps advance a temporary particle until the original interval is complete.
3. **Apply.** The handler replaces the flagged displacement only after completing the interval and checking that the endpoint, including rounding to the particle's storage precision, remains inside the grid in a cell with at least one wet node. Other particles and the simulation timestep are unchanged.

`freeze_flag` is a boolean array aligned with the particle arrays, not an array of particle IDs. The detector resets it at each call and marks the particles detected in that call. The handler reads the flag without clearing it, so an optional observer placed between detector and handler can record the detections.

## Scope and limitations

- For computational efficiency, the detector targets **mixed-to-0/8 entries**. It does not recover particles already in a non-wet cell or diagnose every form of low mobility.
- Correction checks substep endpoints. It does not ensure that every internal RK evaluation or the path between endpoints remains in wet or mixed cells. Avoiding numerical freezing does not establish physical trajectory accuracy or prescribe a seabed boundary condition.
- The kernels retain the velocity interpolation method configured in your `FieldSet`. They do not select or modify the slip condition.
- Correction is bounded by 60 timestep halvings and 2,048 RK trials per flagged particle. If these limits are exhausted, or temporal progress becomes unrepresentable, or the final rounded endpoint is invalid, the handler issues a `RuntimeWarning` and retains the **complete original displacement**. That particle can therefore still enter a 0/8 cell (becoming indefinitely frozen) if the handler fails.
- Curvilinear, staggered, nested and periodically wrapped grids are outside the current supported scope.

Detection checks proposed endpoints in each coordinate's storage precision. Correction uses float64 temporary particles and checks the final displacement in the original particle's storage precision. The included ocean example uses float64 coordinates and displacements; synthetic checks also cover float32 endpoint rounding.

## Run the tests

From the repository root, run the tests with Parcels, NumPy, xarray and `pytest` available. A reproducible environment is described in the [example guide](examples/README.md#optional-pixi-environment):

```bash
python -m pytest tests/ -q
```

The tests use small synthetic fields and require no Copernicus credentials or data downloads. `tests/test_boundary_handling.py` and `tests/test_particle_precision.py` cover detection, grid exits, correction failure and particle-storage precision for RK2 and RK4. `tests/test_combined_kernels.py` checks that combined and separate execution agree, including failed corrections. `tests/test_example_rk4.py` checks the notebook's event recording and output times without running the ocean simulation.

## Ocean simulation example

The executed [Jupyter notebook](examples/simulation_rk4.ipynb) contains a three-month Copernicus Marine simulation (1 January–1 April 2025), figures and an animation of trajectories and detector activations. Read the [example guide](examples/README.md) for requirements and rerun instructions. Figures and video are embedded in the notebook; raw simulation outputs are excluded from Git.

## Contact

For questions, bug reports or suggestions, open an [issue in this repository](https://github.com/Parcels-code/handling_frozen_particles/issues). For bug reports, include your Parcels version, whether you use RK2 or RK4, the error message and a small example that reproduces the problem.

## Citation

If you use these kernels in your work, please cite **Handling frozen particles** using the metadata in [`CITATION.cff`](CITATION.cff). GitHub uses this file to provide formatted APA and BibTeX citations through **Cite this repository**.

These kernels use the Parcels framework. Please also cite Parcels following its [official citation metadata](https://github.com/Parcels-code/Parcels/blob/main/CITATION.cff).
