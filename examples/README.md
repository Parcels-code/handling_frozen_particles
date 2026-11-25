# Near-bottom RK4 simulation and animation

This example shows how the freeze detector and RK4 handler identify proposed endpoints in non-wet cells and recalculate the affected advection steps to prevent numerical freezing near complex seabed boundaries. The executed notebook simulates the three-month trajectories of 10,000 near-bottom particles using Copernicus Marine velocity fields and visualizes both particle motion and detector activations.

Open [simulation_rk4.ipynb](simulation_rk4.ipynb). This is the complete example: simulation, detector-event recording, figures and animation are in the same notebook. Saved figures and video can be viewed without rerunning the simulation; video playback requires Jupyter or VS Code.

## Configuration

The example releases 10,000 particles 10 m above the seabed between 125–135°E and 30–40°N. It uses a larger study domain of 115–150°E and 10–40°N, hourly integration and output, float64 coordinates, native RK4 and partial-slip interpolation. The run covers **1 January–1 April 2025 (90 days)**. Dataset versions, the random seed and other parameters are in the notebook's configuration cell.

Rerunning requires Copernicus Marine credentials, network access and time for computation and data transfer. Changing the period, particle count or domain changes the experiment and may remove detector activations.

## Run the notebook

1. Open the repository in VS Code or Jupyter and select a Python environment with Parcels v4, Copernicus Marine, Matplotlib, cmocean, Pillow, PyArrow and IPython. The optional Pixi environment below provides these dependencies and a notebook kernel.
2. Configure Copernicus Marine credentials if needed, following the [mask-loading tutorial](../tutorials/load_mask_copernicus_marine.md).
3. Open the notebook with its working directory set to the repository root or `examples/`. Check the configuration, choose an unused `OUTPUT` directory and run the cells in order.

The animation cell uses [Pixi](https://pixi.sh/latest/installation/) to obtain and cache FFmpeg 7.1.1. Pixi must be available even when using your own Python environment for this notebook; its first FFmpeg invocation requires internet access. The reusable freeze kernels themselves do not require Pixi.

The notebook writes to `examples/results/notebook_rk4/` by default:

| File | Content |
| --- | --- |
| `trajectories.parquet` | Hourly positions, particle IDs and release depths |
| `detector_events.csv` | ID, time and starting x/y/z for each detector activation |
| `frame_times.npy` | Actual output times, including frames without surviving particles |
| `bathymetry.nc` | Seabed depth and surface mask used for plotting |
| `animation_rk4_24fps.mp4` | Animation sampled from the saved hourly positions |

The installed Parcels version and, when available, its Git revision are printed in the notebook and saved in the Parquet metadata. The detector's internal `freeze_flag` is not written to the Parquet file; detector activations are recorded separately in `detector_events.csv`. Raw outputs are excluded from Git; the notebook retains its displayed figures and embedded video.

Existing output directories are not overwritten. For a repeat run, change `OUTPUT` and restart the notebook kernel before running all cells again. See [retry after a failed run](../tutorials/use_freeze_kernels.md#retry-the-ocean-example-after-a-failed-start).

## Read the figures and animation

Particles are cyan dots. Each detector activation adds a red marker at the **start of the flagged step**; it stays at that position as the particle continues moving (repeated activations remain separate events). A red marker is neither a permanently frozen particle nor proof that correction succeeded, but just a sign of detector activation; you can always check whether any particle is frozen (ended in dry cell) by examining the final positions in the Parquet file: **remember that once a particle enters a dry cell, it cannot leave it, and therefore remains at that position until the end of the simulation.**

The animation shows one saved position every three simulated hours at 24 frames per second. The three-month run produces about 30 seconds of video.

Surface recovery and deletion of particles leaving the study domain are choices made by this example: they are separate from the reusable freeze kernels.

## Optional Pixi environment

The repository provides `pixi.toml` and `pixi.lock` for 64-bit Windows (`win-64`), 64-bit Linux (`linux-64`), Intel macOS (`osx-64`) and Apple silicon macOS (`osx-arm64`). With Pixi 0.78.0 or newer, run from the repository root:

```bash
pixi install --locked
pixi run --locked test
```

Then select `.pixi/envs/default/bin/python` as the notebook kernel. Tests use small synthetic fields and do not require Copernicus credentials or ocean-data downloads.

The manifest requires Parcels **4.0.3 or newer** from conda-forge; the lock file records the exact resolved package versions. Normal runs retain those locked versions. To update Parcels deliberately and check the kernels:

```bash
pixi update --environment default parcels
pixi run --locked test
```
