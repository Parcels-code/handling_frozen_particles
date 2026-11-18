# Use the freeze detector and handlers in your simulation

Start with a working Parcels v4 simulation containing your velocity `fieldset`, a particle set `pset`, and your chosen `runtime` and positive `dt`. Check the [supported grids and requirements](../README.md#requirements) before using these kernels.

## Make the modules available

Copy the following three directories next to your simulation script, including their `__init__.py` files. This provides both the combined and separate kernels:

```text
your_simulation.py
freeze_detector/
    __init__.py
    freeze_detector.py
freeze_handler/
    __init__.py
    freeze_handler_rk2.py
    freeze_handler_rk4.py
Combined_Kernels_to_Handle_Frozen_Particles/
    __init__.py
    handle_frozen_particles.py
```

## Provide the mask

In the examples below, `mask` is your already loaded static nodal mask: an `xarray.DataArray` with `1` for wet nodes and `0` for non-wet nodes, aligned exactly with the velocity grid. For the Copernicus Marine product used in our examples, follow the [mask-loading tutorial](load_mask_copernicus_marine.md).

Attach the mask to the same `fieldset` used by `pset`. Call `fieldset.add_context("mask", mask)` only once: if you already did this while loading the mask, omit that line from the example.

## Combined kernels

The combined kernel calls the detector and then the matching handler. Use **one** of the following examples in place of your existing `pset.execute()` call. Keep your own output arguments and simulation-specific settings. The mask is still required.

### RK2

```python
import parcels

from Combined_Kernels_to_Handle_Frozen_Particles import HandleFrozenParticlesRK2

fieldset.add_context("mask", mask)

pset.execute(
    kernels=[parcels.kernels.AdvectionRK2_3D, HandleFrozenParticlesRK2],
    runtime=runtime,
    dt=dt,
)
```

### RK4

```python
import parcels

from Combined_Kernels_to_Handle_Frozen_Particles import HandleFrozenParticlesRK4

fieldset.add_context("mask", mask)

pset.execute(
    kernels=[parcels.kernels.AdvectionRK4_3D, HandleFrozenParticlesRK4],
    runtime=runtime,
    dt=dt,
)
```

## Separate detector and handler

Alternatively, use **one** of the following equivalent sequences. The detector is the same in both examples; the handler import changes. This form lets you insert an observer between detection and correction, as in the ocean example. You can also use the detector without these handlers if you supply your own handling logic. Do not add the combined kernel to a sequence that already contains the detector and handler.

### RK2

```python
import parcels

from freeze_detector import FreezeDetector
from freeze_handler.freeze_handler_rk2 import FreezeHandler

fieldset.add_context("mask", mask)

pset.execute(
    kernels=[
        parcels.kernels.AdvectionRK2_3D,
        FreezeDetector,
        FreezeHandler,
    ],
    runtime=runtime,
    dt=dt,
)
```

### RK4

```python
import parcels

from freeze_detector import FreezeDetector
from freeze_handler.freeze_handler_rk4 import FreezeHandler

fieldset.add_context("mask", mask)

pset.execute(
    kernels=[
        parcels.kernels.AdvectionRK4_3D,
        FreezeDetector,
        FreezeHandler,
    ],
    runtime=runtime,
    dt=dt,
)
```

## Keep the kernel order

Use **advection → combined kernel**, or **advection → detector → handler**. Both execute detection before correction. The detector examines the proposed endpoint before Parcels applies the displacement. The handler recalculates flagged steps with the corresponding native integrator; pairing an RK2 handler with RK4 advection, or the reverse, is not supported.

Place additional movement kernels, such as settling, wind or diffusion, after this sequence. Their contributions are not corrected by the freeze handler and can still move a particle into a non-wet cell. Retain the surface/domain recovery appropriate to your simulation; these kernels do not impose a boundary policy or delete particles.

## What happens during execution

The detector prepares the cell classification on its first call and reuses it afterwards. No preparation kernel, extra particle variables or diagnostic counters are required. Keep the mask and grid unchanged.

Only particles flagged by the detector are passed to correction. If correction exhausts its work limits or cannot produce a valid endpoint in the particle's storage precision, the handler emits a `RuntimeWarning` identifying the particle and retains its original displacement. Such a particle may still enter a non-wet cell; correction is not guaranteed in every case. See the [scope and limitations](../README.md#scope-and-limitations).

## Retry the ocean example after a failed start

The [included ocean example](../examples/README.md) creates its output directory before opening the Copernicus datasets. An authentication or network failure can therefore leave that directory in place, even if no particle steps were completed. Running the same command again then raises `FileExistsError`, because the example refuses to overwrite an existing directory.

Resolve the original error first. For an authentication problem, configure your Copernicus Marine credentials with:

```bash
pixi run --locked copernicusmarine login
```

Then restart from the repository root with a new, unused output path:

```bash
pixi run --locked simulate-rk4 --output examples/results/rk4_retry
```

This starts the simulation from the beginning; it does not resume the failed attempt. Keep the earlier directory if you need to inspect its partial output. After the new run completes, pass the same directory to the animation:

```bash
pixi run --locked -e animation animate --input examples/results/rk4_retry
```
