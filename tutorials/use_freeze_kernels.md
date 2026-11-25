# Use the freeze detector and handlers in your simulation

Start with a working Parcels v4 simulation containing your velocity `fieldset`, the particle class and initialization data used to create `pset`, and your chosen `runtime` and positive `dt`. Check the [supported grids and requirements](../README.md#requirements) before using these kernels.

## Make the modules available

Copy the complete `src/` directory next to your simulation script, including `__init__.py`. This provides both the combined and separate kernels:

```text
your_simulation.py
src/
    __init__.py
    freeze_detector.py
    freeze_handler_rk2.py
    freeze_handler_rk4.py
    handle_frozen_particles.py
```

## Provide the mask field

Construct the `FieldSet` with a static scalar `parcels.Field` named `mask`: `1` for wet nodes and `0` for non-wet nodes, aligned exactly with the velocity grid. The same `fieldset` must contain `U`, `V`, `W`, `UVW` and `mask` before you create `pset`.

The mask is grid data, so do not add it with `fieldset.add_context()`. Include the source mask in the same field-construction step as the velocities. For the Copernicus Marine product used in our example, follow the [mask-loading tutorial](load_mask_copernicus_marine.md). If your `FieldSet` is already built without the mask, rebuild it with the mask included before creating the `ParticleSet`.

## Add the particle flag

Before creating the `ParticleSet`, add the supplied `FreezeFlag` declaration to the particle class used by your simulation:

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

If you already use a custom particle class, call `add_variable(FreezeFlag)` on that class instead of `parcels.Particle`. Do this before creating `pset`; an existing `ParticleSet` cannot acquire a new `Particle.Variable`. The detector resets and updates `particles.freeze_flag` automatically, and the handler reads it to select particles for correction. Users should not modify it during execution. Because `FreezeFlag` has `to_write=False`, it is not added to particle output files.

## Combined kernels

The combined kernel calls the detector and then the matching handler. Use **one** of the following examples in place of your existing `pset.execute()` call. Keep your own output arguments and simulation-specific settings.

### RK2

```python
import parcels

from src import HandleFrozenParticlesRK2

pset.execute(
    kernels=[parcels.kernels.AdvectionRK2_3D, HandleFrozenParticlesRK2],
    runtime=runtime,
    dt=dt,
)
```

### RK4

```python
import parcels

from src import HandleFrozenParticlesRK4

pset.execute(
    kernels=[parcels.kernels.AdvectionRK4_3D, HandleFrozenParticlesRK4],
    runtime=runtime,
    dt=dt,
)
```

## Separate detector and handler

Alternatively, use **one** of the following equivalent sequences. The detector is the same in both examples; the handler import changes (for RK2 or RK4). This form lets you insert an observer between detection and correction, as in the ocean example. **You can use the detector without these handlers, if you supply your own handling logic.** 
Do not add the combined kernel to a sequence that already contains the detector and handler.

### RK2

```python
import parcels

from src import FreezeDetector
from src.freeze_handler_rk2 import FreezeHandler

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

from src import FreezeDetector
from src.freeze_handler_rk4 import FreezeHandler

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

Use **advection → combined kernel**, or **advection → detector → handler**. Both execute detection before correction. The detector examines the proposed endpoint before Parcels applies the displacement. The handler recalculates flagged steps with the corresponding native integrator.

**Place additional movement kernels, such as settling, wind or diffusion, after this sequence.**
Their contributions are not corrected by the freeze handler and can still move a particle into a non-wet cell. Retain the surface/domain recovery appropriate to your simulation; these kernels do not impose a boundary policy or delete particles.

## What happens during execution

The detector prepares the cell classification on its first call and reuses it afterwards.
Only particles flagged by the detector are passed to correction (handler).
The per-particle `freeze_flag` array is boolean and aligned with the particle arrays; it does not contain particle IDs. An observer placed after the detector and before the handler can read it with `np.flatnonzero(particles.freeze_flag)`.
If correction exhausts its work limits or cannot produce a valid endpoint in the particle's storage precision, the handler emits a `RuntimeWarning` identifying the particle and retains its original displacement (so, it will end in a dry cell, becoming a frozen particle). See the [scope and limitations](../README.md#scope-and-limitations).

## Retry the ocean example after a failed start

The [ocean notebook](../examples/simulation_rk4.ipynb) refuses to overwrite an existing output directory. A failure after the simulation cell creates that directory can leave partial results behind. An earlier authentication or input-loading failure may happen before the directory exists.

Resolve the original error first. For an authentication problem, configure your Copernicus Marine credentials as described in the [mask-loading tutorial](load_mask_copernicus_marine.md).

Restart the notebook kernel to clear the previous particle set and open streams. In the configuration cell, choose a new output directory, for example:

```python
OUTPUT = examples / "results" / "notebook_rk4_retry"
```

Run the cells in order from the beginning. This starts a new simulation; it does not resume the failed attempt. Keep the previous directory if you need its partial results. The plotting and animation cells use the same `OUTPUT` automatically.
