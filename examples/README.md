# Near-bottom RK4 simulation and animation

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

The installed Parcels version and available Git revision are printed in the notebook and saved in the Parquet metadata. Raw outputs are excluded from Git; the notebook retains its displayed figures and embedded video.

Existing output directories are not overwritten. For a repeat run, change `OUTPUT` and restart the notebook kernel before running all cells again. See [retry after a failed run](../tutorials/use_freeze_kernels.md#retry-the-ocean-example-after-a-failed-start).

## Read the figures and animation

Particles are cyan. Each detector activation adds a red marker at the **start of the flagged step**; it stays at that position as the particle continues moving. Repeated activations remain separate events, including those from particles deleted later. A red marker is neither a permanently frozen particle nor proof that correction succeeded; handler failures still emit warnings.

The plot covers the release region, while the title counts particles in the full study domain. The animation shows one saved position every three simulated hours at 24 frames per second, without inserting intermediate positions; the final saved frame is always included. The three-month run produces about 30 seconds of video. All detector activations are retained: events between displayed frames appear in the next frame and remain visible afterwards. Bathymetry uses discrete `cmocean.deep` colours; map cells are grey only when all four surface corners are non-wet.

Surface recovery and deletion of particles leaving the study domain are choices made by this example. They are separate from the reusable freeze kernels. The notebook explains the kernel order and why its event recorder sits between detector and handler.

## Optional Pixi environment

The repository provides `pixi.toml` and `pixi.lock` for **64-bit Linux (`linux-64`)**. With Pixi 0.78.0 or newer, run from the repository root:

```bash
pixi install --locked
pixi run --locked test
```

Then select `.pixi/envs/default/bin/python` as the notebook kernel. Tests use small synthetic fields and do not require Copernicus credentials or ocean-data downloads.

The manifest follows Parcels `main`; the lock file records the exact installed revision. Normal runs retain that revision. To update Parcels deliberately and check the kernels:

```bash
pixi update --environment default parcels
pixi run --locked test
```
