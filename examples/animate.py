#!/usr/bin/env python3
"""Animate saved RK4 trajectories and step-start detector events offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pyarrow.parquet as pq
import xarray as xr
from matplotlib import MatplotlibDeprecationWarning

with warnings.catch_warnings():
    warnings.simplefilter("ignore", MatplotlibDeprecationWarning)
    import cmocean

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D

HOUR_SECONDS = 3600.0
FPS = 72
BATHYMETRY_LEVELS = [0, 20, 50, 100, 200, 400, 600, 800, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
ACTIVE_COLOR, EVENT_COLOR = "#00d5ff", "#ff0000"
DEFAULT_INPUT = Path(__file__).resolve().parent / "results" / "rk4"


def _column_index(parquet_file: pq.ParquetFile, name: str) -> int:
    names = parquet_file.schema_arrow.names
    if name not in names:
        raise ValueError(f"Missing required Parquet column: {name}")
    return names.index(name)


def read_hourly_times(
    parquet_file: pq.ParquetFile, *, hour_seconds: float = HOUR_SECONDS, recorded_times=None
) -> np.ndarray:
    """Return one finite, uniformly hourly timestamp per Parquet row group."""
    if parquet_file.metadata.num_row_groups == 0:
        raise ValueError("The trajectory Parquet has no row groups")
    if recorded_times is not None and len(recorded_times) != parquet_file.metadata.num_row_groups:
        raise ValueError("Recorded output times do not match the number of Parquet row groups")
    time_column = _column_index(parquet_file, "t")
    times = []
    for index in range(parquet_file.metadata.num_row_groups):
        if parquet_file.metadata.row_group(index).num_rows == 0 and recorded_times is not None:
            time = float(recorded_times[index])
            if not np.isfinite(time):
                raise ValueError("Recorded output time is not finite")
            times.append(time)
            continue
        statistics = parquet_file.metadata.row_group(index).column(time_column).statistics
        if statistics is None or not statistics.has_min_max:
            values = parquet_file.read_row_group(index, columns=["t"])["t"].to_numpy()
            if values.size == 0 or not np.all(values == values[0]):
                raise ValueError(f"Row group {index} does not contain one time")
            time_min = float(values[0])
            time_max = time_min
        else:
            time_min = float(statistics.min)
            time_max = float(statistics.max)
        if not np.isfinite(time_min) or time_min != time_max:
            raise ValueError(f"Row group {index} does not contain one finite time")
        times.append(time_min)
    frame_times = np.asarray(times, dtype=np.float64)
    if recorded_times is not None and not np.array_equal(frame_times, recorded_times):
        raise ValueError("Recorded output times disagree with the trajectory timestamps")
    if frame_times.size > 1 and not np.allclose(np.diff(frame_times), hour_seconds, rtol=0.0, atol=1.0e-6):
        raise ValueError(f"Stored frame times must differ by exactly {hour_seconds:g} seconds")
    return frame_times


def read_frame(parquet_file: pq.ParquetFile, row_group_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Read finite horizontal positions and unique IDs from one saved hour."""
    table = parquet_file.read_row_group(row_group_index, columns=["x", "y", "particle_id"])
    x = table["x"].to_numpy(zero_copy_only=False)
    y = table["y"].to_numpy(zero_copy_only=False)
    particle_ids = table["particle_id"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    positions = np.column_stack((x, y))
    if not np.isfinite(positions).all():
        raise ValueError(f"Row group {row_group_index} contains non-finite positions")
    if np.unique(particle_ids).size != particle_ids.size:
        raise ValueError(f"Row group {row_group_index} contains duplicate particle IDs")
    return positions, particle_ids


def build_bathymetry_style():
    """Return the discrete cmocean deep palette and depth norm."""
    cmap = cmocean.cm.deep.resampled(len(BATHYMETRY_LEVELS)).copy()
    cmap.set_bad("lightgray")
    norm = BoundaryNorm(BATHYMETRY_LEVELS, cmap.N, extend="max")
    return cmap, norm


def load_cell_bathymetry(path):
    """Use nodes as cell corners; only four dry surface nodes make map land."""
    with xr.open_dataset(path) as data:
        longitude = np.asarray(data.longitude.values)
        latitude = np.asarray(data.latitude.values)
        depth = np.asarray(data.deptho.transpose("latitude", "longitude").values, dtype=np.float64)
        mask = np.asarray(data.surface_mask.transpose("latitude", "longitude").values)
    if depth.shape != (len(latitude), len(longitude)) or mask.shape != depth.shape:
        raise ValueError("Bathymetry and surface mask do not match the horizontal grid")
    if not np.all((mask == 0) | (mask == 1)) or not np.isfinite(depth[mask == 1]).all():
        raise ValueError("Invalid wet-node bathymetry or surface mask")
    land = mask == 0
    depth = np.where(land, 0.0, depth)
    cell_depth = (depth[:-1, :-1] + depth[:-1, 1:] + depth[1:, :-1] + depth[1:, 1:]) / 4.0
    cell_land = land[:-1, :-1] & land[:-1, 1:] & land[1:, :-1] & land[1:, 1:]
    return longitude, latitude, np.ma.masked_where(cell_land, cell_depth)


def load_events(path, parquet_file, times):
    """Validate exact step-start times, stable IDs and positions against output."""
    time_to_frame = {float(t): frame for frame, t in enumerate(times)}
    events = []
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["particle_id", "t", "x", "y", "z"]:
            raise ValueError("Detector-event CSV has incorrect columns")
        for row in reader:
            t, x, y, z = (float(row[name]) for name in ("t", "x", "y", "z"))
            if not np.isfinite([t, x, y, z]).all() or t not in time_to_frame:
                raise ValueError("Detector event does not match a saved frame time")
            frame = time_to_frame[t]
            if frame == len(times) - 1:
                raise ValueError("Detector event has no following saved output interval")
            events.append({"frame": frame, "particle_id": int(row["particle_id"]), "time": t, "position": [x, y, z]})
    events.sort(key=lambda event: event["frame"])
    current_frame, positions = None, {}
    for event in events:
        if event["frame"] != current_frame:
            current_frame = event["frame"]
            table = parquet_file.read_row_group(current_frame, columns=["particle_id", "x", "y", "z"])
            ids = table["particle_id"].to_numpy()
            if len(np.unique(ids)) != len(ids):
                raise ValueError("Duplicate particle IDs in event frame")
            xyz = np.column_stack([table[name].to_numpy() for name in ("x", "y", "z")])
            positions = dict(zip(ids, xyz, strict=True))
        if event["particle_id"] not in positions or not np.array_equal(
            positions[event["particle_id"]], event["position"]
        ):
            raise ValueError("Detector event ID or position disagrees with the saved start of step")
    return events


class DetectorArtists:
    """Keep all particles cyan and retain each event at its recorded position."""

    def __init__(self, axes, events):
        self.events = events
        self.cyan = axes.scatter([], [], s=8, color=ACTIVE_COLOR, alpha=0.68, linewidths=0, zorder=1)
        self.red = axes.scatter([], [], s=8, color=EVENT_COLOR, alpha=0.90, linewidths=0, zorder=2)
        self.draw_order = [self.cyan, self.red]
        for artist in self.draw_order:
            artist.set_animated(True)

    def update(self, frame, positions):
        """Update particle positions and retain events through the current frame."""
        self.cyan.set_offsets(positions)
        fixed = [event["position"][:2] for event in self.events if event["frame"] <= frame]
        self.red.set_offsets(np.asarray(fixed).reshape(-1, 2))


def create_scene(events, bathymetry_path, bounds):
    """Build the map, particle markers and cached background for rendering."""
    longitude, latitude, deptho = load_cell_bathymetry(bathymetry_path)
    cmap, norm = build_bathymetry_style()
    figure, axes = plt.subplots(figsize=(16, 9), dpi=120)
    mesh = axes.pcolormesh(longitude, latitude, deptho, cmap=cmap, norm=norm, shading="flat", zorder=0)
    colorbar = figure.colorbar(mesh, ax=axes, ticks=BATHYMETRY_LEVELS, extend="max", pad=0.025)
    colorbar.set_label("Seafloor depth (m)", fontsize=11)
    axes.set_xlim(*bounds[:2])
    axes.set_ylim(*bounds[2:])
    axes.set_xlabel("Longitude (°E)", fontsize=11)
    axes.set_ylabel("Latitude (°N)", fontsize=11)
    axes.grid(color="gray", linewidth=0.4, alpha=0.4)
    axes.legend(
        handles=[
            Line2D([0], [0], linestyle="none", marker="o", color=color, markersize=6, label=label)
            for color, label in ((ACTIVE_COLOR, "Particle"), (EVENT_COLOR, "Detector activation"))
        ],
        loc="upper right",
        frameon=True,
        fontsize=9,
    )
    title = axes.set_title("RK4 — Hourly particle positions\n", fontsize=15, pad=13)
    scene = DetectorArtists(axes, events)
    figure.tight_layout()
    title.set_animated(True)
    axes.get_legend().set_animated(True)
    figure.canvas.draw()
    background = figure.canvas.copy_from_bbox(figure.bbox)
    return figure, axes, scene, title, background


def draw_frame(figure, axes, scene, title, background, frame, time, positions, origin):
    """Draw one saved frame over the cached background."""
    figure.canvas.restore_region(background)
    scene.update(frame, positions)
    date = origin + np.timedelta64(round(time), "s")
    date_text = np.datetime_as_string(date, unit="m").replace("T", " ")
    title.set_text(f"RK4 — Hourly particle positions\n{date_text} UTC  |  particles in full domain: {len(positions):,}")
    for artist in [*scene.draw_order, title, axes.get_legend()]:
        axes.draw_artist(artist)
    figure.canvas.blit(figure.bbox)


def create_animation(input_directory, ffmpeg=None):
    """Validate saved outputs and render the trajectory video and preview."""
    directory = Path(input_directory)
    manifest = json.loads((directory / "run.json").read_text())
    if manifest.get("completed") is not True:
        raise ValueError("The simulation is not marked complete")
    for name in ("trajectories.parquet", "detector_events.csv", "bathymetry.nc"):
        with (directory / name).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != manifest.get("sha256", {}).get(name):
            raise ValueError(f"Run-file checksum mismatch: {name}")
    output = directory / "animation_rk4.mp4"
    preview = directory / "animation_rk4.preview.png"
    for path in (output, preview):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    if ffmpeg is None:
        executable = shutil.which("pixi")
        if executable is None:
            raise FileNotFoundError("Install Pixi or provide an FFmpeg executable with --ffmpeg")
        encoder = [executable, "exec", "--spec", "ffmpeg==7.1.1", "ffmpeg"]
    else:
        executable = shutil.which(str(ffmpeg))
        if executable is None:
            raise FileNotFoundError(f"FFmpeg not found: {ffmpeg}")
        encoder = [executable]
    parquet_file = pq.ParquetFile(directory / "trajectories.parquet")
    times = read_hourly_times(
        parquet_file, hour_seconds=manifest["output_interval_seconds"], recorded_times=manifest["frame_times_seconds"]
    )
    events = load_events(directory / "detector_events.csv", parquet_file, times)
    attrs = parquet_file.schema_arrow.field("t").metadata or {}
    units = attrs.get(b"units", b"").decode()
    if not units.startswith("seconds since "):
        raise ValueError("Trajectory time must be expressed in seconds since a recorded origin")
    origin = np.datetime64(units.removeprefix("seconds since "))
    expected_range = np.array(
        [(np.datetime64(manifest[key]) - origin) / np.timedelta64(1, "s") for key in ("release_time", "end_time")]
    )
    if not np.array_equal(times[[0, -1]], expected_range):
        parquet_file.close()
        raise ValueError("Saved frames disagree with the configured simulation time range")
    figure, axes, scene, title, background = create_scene(events, directory / "bathymetry.nc", manifest["view_bounds"])
    width, height = figure.canvas.get_width_height()
    with tempfile.NamedTemporaryFile(prefix=".animation_", suffix=".mp4", dir=directory, delete=False) as stream:
        temporary_output = Path(stream.name)
    command = [
        *encoder,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-b:v",
        "8000k",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary_output),
    ]
    process = None
    try:
        # A temporary stderr file avoids filling an unread pipe if encoding fails.
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                for frame, time in enumerate(times):
                    positions, _ = read_frame(parquet_file, frame)
                    draw_frame(figure, axes, scene, title, background, frame, time, positions, origin)
                    process.stdin.write(figure.canvas.buffer_rgba())
                    if frame % 500 == 0:
                        print(f"Rendered {frame + 1}/{len(times)} frames", flush=True)
                process.stdin.close()
            except BrokenPipeError:
                process.wait()
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(f"FFmpeg failed: {errors.read().decode(errors='replace')}")
        from PIL import Image

        Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).save(preview)
        temporary_output.replace(output)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
        temporary_output.unlink(missing_ok=True)
        plt.close(figure)
        parquet_file.close()
    print(f"Saved {output}: {len(times)} frames, {len(events)} detector events", flush=True)
    return output


def main():
    """Parse command-line options and create the animation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Completed simulation results directory")
    parser.add_argument("--ffmpeg", help="Existing FFmpeg executable; otherwise use Pixi's cached FFmpeg 7.1.1")
    args = parser.parse_args()
    create_animation(args.input, args.ffmpeg)


if __name__ == "__main__":
    main()
