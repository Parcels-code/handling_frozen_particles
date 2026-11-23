# Near-bottom RK4 simulation and animation

This example uses native RK4 advection with the detector and handler provided by this repository. It releases particles near the seabed, streams three-dimensional Copernicus Marine velocities, and saves detector activations for an offline animation.

For a three-month, cell-by-cell version (1 January–1 April 2025), open [simulation_rk4.ipynb](simulation_rk4.ipynb). It contains the simulation, static figures and animation without importing the two scripts below. After installing the environment, select the repository's `.pixi/envs/default/bin/python` interpreter as the notebook kernel. The `.py` scripts remain available for command-line use.

## Configuration

The script configuration uses 10,000 particles released 10 m above the seabed between 125–135°E and 30–40°N; a larger velocity/study domain of 115–150°E and 10–40°N; 1 January to 30 June 2025; hourly integration and output; float64 coordinates; native RK4 and partial-slip interpolation. The random seed and dataset versions are specified in `simulation_rk4.py`.

These are full ocean-simulation settings, not a quick demonstration. They require network access, Copernicus Marine credentials and time for computation and data transfer. Parameters are grouped at the beginning of `simulation_rk4.py`. Reducing the particle count, period or domain changes the experiment and may remove detector activations.

## Reproduce the tested environment

The repository includes `pixi.toml` and `pixi.lock` to recreate the tested environment on **64-bit Linux (`linux-64`)**. Other platforms are not included in this configuration. Install [Pixi](https://pixi.sh/latest/installation/) version 0.78.0 or newer, then run these commands from the repository root:

```bash
pixi install --locked
pixi run --locked test
```

The first command installs the locked dependencies into `.pixi/` inside this repository. The second runs the synthetic kernel and example tests; no Copernicus credentials or ocean-data downloads are needed for them. Installation itself requires access to the package repositories and GitHub.

To activate the environment for your own commands:

```bash
pixi shell --locked
```

`pixi.toml` selects Parcels from its GitHub `main` branch. `pixi.lock` retains the exact resolved package versions, including the Parcels revision listed in the [requirements](../README.md#requirements). Keep both files; `--locked` prevents an implicit change to the recorded dependency resolution. Copernicus Marine is included for the mask-loading tutorial.

To update Parcels from `main` and run the tests:

```bash
pixi update --environment default parcels
pixi run --locked test
```

Normal runs keep the recorded revision until you update it.

This environment is optional if you already have a compatible Parcels installation. Using the kernels does not require Pixi.

## Run the simulation

Use the environment described above and run the following commands from the repository root. If needed, configure your credentials once with `pixi run --locked copernicusmarine login`.

```bash
pixi run --locked simulate-rk4
```

The simulation writes a new `examples/results/rk4/` directory:

| File | Content |
| --- | --- |
| `trajectories.parquet` | Hourly positions, particle IDs and release depths |
| `detector_events.csv` | ID, time and starting x/y/z for every detector activation |
| `bathymetry.nc` | The two-dimensional depth and surface mask used for the map |
| `run.json` | Configuration, actual output times, file checksums and completion flag |

Both `run.json` and the Parquet metadata distinguish `parcels_reference_commit` (the experiment's reference revision) from `parcels_version` and `parcels_commit` (the running package version and its Git revision recorded in the installation metadata). If the installation does not record a Git revision, `parcels_commit` is `"unknown"`; it is never replaced with the reference commit.

The script refuses to overwrite an existing directory. Use a different path for another run:

```bash
pixi run --locked simulate-rk4 --output examples/results/rk4_second_run
```

If a failed start has already created the output directory, follow [Retry the ocean example after a failed start](../tutorials/use_freeze_kernels.md#retry-the-ocean-example-after-a-failed-start).

Surface-crossing particles are returned to the first resolved depth, and particles whose proposed endpoints lie outside the study domain are deleted. These recovery policies belong to this simulation, not to the reusable detector or handler.

Keep the integration and output intervals equal so that every detector event has a saved starting position. The period must end on an output time; the script checks both requirements before opening data.

## Record detector activations

The kernel order is:

```text
AdvectionRK4_3D → FreezeDetector → RecordDetectorEvents → FreezeHandler
               → KeepInOcean → DeleteOutsideStudyDomain
```

`RecordDetectorEvents` is defined only in the example. It reads `fieldset.freeze_flagged_indices` and saves the stable particle ID, time and position before the handler acts. It changes no particle values and adds no particle counters. The time uses the same numeric origin as the trajectory Parquet.

An event means **the detector flagged a proposed mixed-to-non-wet transition**. It does not prove that correction succeeded. Handler failures still emit their usual warnings. Events are retained even if a later kernel deletes the particle; repeated activations of the same particle remain separate records.

## Create the animation

After the simulation finishes:

```bash
pixi run --locked -e animation animate
```

For a different results directory:

```bash
pixi run --locked -e animation animate --input examples/results/rk4_second_run
```

This creates `animation_rk4.mp4` and `animation_rk4.preview.png` in that directory, without reopening Copernicus. Existing videos or previews are not overwritten.

Pixi installs the separate, locked animation environment on first use. This keeps its pinned plotting dependencies separate from the simulation dependencies. The script uses `pixi exec` to obtain and cache FFmpeg 7.1.1 separately; initial installation requires internet access. Alternatively, pass `--ffmpeg /path/to/ffmpeg` to use an existing executable. No ocean data are downloaded by the animation.

Particles remain cyan. Each detector activation adds a red marker at the **start of the flagged step**; it stays fixed while the particle continues moving. The marker has the same size as a particle. A red marker is neither a frozen particle nor its corrected endpoint.

Before rendering, the animation checks the three input files against their saved checksums, then validates the output times and each event's ID and position. It shows every hourly output at 72 frames per second (1920 × 1080), without inventing intermediate positions. The map covers the release region; the title counts particles in the entire simulation domain, including those outside the view. If no particles remain, subsequent frames still show the earlier event markers, using the output times recorded during execution.

The background uses discrete `cmocean.deep` depths. Map cells are grey only when all four surface corner nodes are non-wet; mixed surface cells retain a bathymetric colour. This drawing convention is separate from the detector's three-dimensional eight-node classification. The static background is cached, and trajectories are read one saved hour at a time.

Results are excluded from Git. The example has offline checks in `tests/test_example_rk4.py`; a completed synthetic check does not establish full ocean-run equivalence.
