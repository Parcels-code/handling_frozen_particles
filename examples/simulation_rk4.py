#!/usr/bin/env python3
"""Run RK4 near-bottom-releases example simulation and record detector activations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np

import parcels
from parcels._core.particle import get_default_particle
from parcels.interpolators import XPartialslip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freeze_detector import FreezeDetector
from freeze_handler.freeze_handler_rk4 import FreezeHandler

# 1. Experiment configuration

EXPERIMENT_NAME = "Near-bottom RK4"
PARCELS_REFERENCE_COMMIT = "f9319788f4d2d8b16342b3a33e4232ade8557448"
SPATIAL_DTYPE = np.float64
BOTTOM_PARTICLE_COUNT = 10_000
BOTTOM_CLEARANCE_M = 10.0
RANDOM_SEED = 20261016

STUDY_LONGITUDE_MIN = 115.0
STUDY_LONGITUDE_MAX = 150.0
STUDY_LATITUDE_MIN = 10.0
STUDY_LATITUDE_MAX = 40.0
VELOCITY_MARGIN_DEGREES = 0.5

# Restrict release only; particles may subsequently leave this rectangle.
RELEASE_LONGITUDE_MIN = 125.0
RELEASE_LONGITUDE_MAX = 135.0
RELEASE_LATITUDE_MIN = 30.0
RELEASE_LATITUDE_MAX = 40.0

RELEASE_TIME = np.datetime64("2025-01-01T00:00:00")
END_TIME = np.datetime64("2025-06-30T00:00:00")
INTEGRATION_DT = np.timedelta64(1, "h")
OUTPUT_DT = np.timedelta64(1, "h")

UV_DATASET = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"
W_DATASET = "cmems_mod_glo_phy-wcur_anfc_0.083deg_P1D-m"
STATIC_DATASET = "cmems_mod_glo_phy_anfc_0.083deg_static"
DYNAMIC_VERSION = "202406"
STATIC_VERSION = "202211"
COPERNICUS_SERVICE = "arco-geo-series"
COPERNICUS_CHUNK_SIZE_LIMIT = 1

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "rk4"


# 2. Streamed fields and bottom release.


def copernicus_open_requests():
    """Return velocity and static-mask requests on the same buffered grid."""
    shared = {
        "service": COPERNICUS_SERVICE,
        "chunk_size_limit": COPERNICUS_CHUNK_SIZE_LIMIT,
    }
    dynamic_time = {
        "start_datetime": str(RELEASE_TIME),
        "end_datetime": str(END_TIME),
    }
    dynamic_space = {
        "minimum_longitude": STUDY_LONGITUDE_MIN - VELOCITY_MARGIN_DEGREES,
        "maximum_longitude": STUDY_LONGITUDE_MAX + VELOCITY_MARGIN_DEGREES,
        "minimum_latitude": STUDY_LATITUDE_MIN - VELOCITY_MARGIN_DEGREES,
        "maximum_latitude": STUDY_LATITUDE_MAX + VELOCITY_MARGIN_DEGREES,
    }
    return {
        "uv": {
            "dataset_id": UV_DATASET,
            "dataset_version": DYNAMIC_VERSION,
            "variables": ["uo", "vo"],
            **dynamic_time,
            **dynamic_space,
            **shared,
        },
        "w": {
            "dataset_id": W_DATASET,
            "dataset_version": DYNAMIC_VERSION,
            "variables": ["wo"],
            **dynamic_time,
            **dynamic_space,
            **shared,
        },
        "bathymetry": {
            "dataset_id": STATIC_DATASET,
            "dataset_version": STATIC_VERSION,
            "dataset_part": "bathy",
            "variables": ["deptho", "deptho_lev", "mask"],
            **dynamic_space,
            **shared,
            "service": "static-arco",
        },
    }


def surface_depth_from_dataset(dataset):
    """Return the first actual Copernicus velocity depth."""
    depths = np.asarray(dataset["depth"].values, dtype=np.float64)
    if depths.ndim != 1 or depths.size == 0:
        raise ValueError("The depth coordinate must be a non-empty 1D axis")
    if not np.isfinite(depths).all() or not np.all(np.diff(depths) > 0.0):
        raise ValueError("The depth coordinate must be finite and strictly increasing")
    return float(depths[0])


def select_bottom_release_points(
    bathymetry,
    *,
    particle_count=BOTTOM_PARTICLE_COUNT,
    clearance_m=BOTTOM_CLEARANCE_M,
    seed=RANDOM_SEED,
):
    """Select distinct marine grid nodes and release at ``deptho-clearance``."""
    if not isinstance(particle_count, (int, np.integer)) or particle_count <= 0:
        raise ValueError("particle_count must be a positive integer")
    if not np.isfinite(clearance_m) or clearance_m <= 0.0:
        raise ValueError("clearance_m must be finite and positive")

    deptho = np.asarray(
        bathymetry["deptho"].transpose("latitude", "longitude").values,
        dtype=np.float64,
    )
    surface_mask = np.asarray(bathymetry["mask"].isel(depth=0).transpose("latitude", "longitude").values)
    depths = np.asarray(bathymetry["depth"].values, dtype=np.float64)
    latitudes = np.asarray(bathymetry["latitude"].values, dtype=np.float64)
    longitudes = np.asarray(bathymetry["longitude"].values, dtype=np.float64)

    if deptho.shape != (latitudes.size, longitudes.size):
        raise ValueError("deptho dimensions do not match latitude and longitude")
    if surface_mask.shape != deptho.shape:
        raise ValueError("surface mask dimensions do not match deptho")

    release_depth = deptho - float(clearance_m)
    candidate_mask = (
        np.isfinite(deptho) & (surface_mask == 1) & np.isfinite(release_depth) & (release_depth >= depths[0])
    )
    candidates = np.flatnonzero(candidate_mask)
    candidate_count = int(candidates.size)
    if candidate_count < particle_count:
        raise ValueError(
            f"There are {candidate_count} valid near-bottom nodes, but {particle_count} particles are required."
        )

    chosen = np.random.default_rng(seed).choice(candidates, size=particle_count, replace=False)
    latitude_index, longitude_index = np.unravel_index(chosen, candidate_mask.shape)
    return {
        "longitude": longitudes[longitude_index],
        "latitude": latitudes[latitude_index],
        "depth": release_depth[latitude_index, longitude_index].astype(SPATIAL_DTYPE),
        "latitude_index": latitude_index,
        "longitude_index": longitude_index,
        "candidate_count": candidate_count,
    }


def _check_matching_coordinates(left, right, coordinates):
    for coordinate in coordinates:
        if not np.array_equal(left[coordinate].values, right[coordinate].values):
            raise ValueError(f"Datasets differ along coordinate {coordinate!r}")


def _check_release_grid_covered_by_velocity(velocity, bathymetry):
    """Require every release-grid coordinate to exist in the velocity grid."""
    _check_matching_coordinates(velocity, bathymetry, ("depth",))
    for coordinate in ("latitude", "longitude"):
        velocity_values = np.asarray(velocity[coordinate].values)
        release_values = np.asarray(bathymetry[coordinate].values)
        if not np.isin(release_values, velocity_values).all():
            raise ValueError(f"Bathymetry {coordinate!r} nodes are not covered by the velocity grid")


def build_velocity_fieldset(uv, vertical):
    """Construct the FieldSet with lateral and lower-Z partial slip on UVW."""
    _check_matching_coordinates(uv, vertical, ("time", "depth", "latitude", "longitude"))
    if RELEASE_TIME not in uv.time.values or END_TIME not in uv.time.values:
        raise ValueError("Copernicus data do not cover the complete simulation interval")

    fields = {"U": uv["uo"], "V": uv["vo"], "W": vertical["wo"]}
    sgrid_dataset = parcels.convert.copernicusmarine_to_sgrid(fields=fields)
    fieldset = parcels.FieldSet.from_sgrid_conventions(sgrid_dataset)
    fieldset.UVW.interp_method = XPartialslip()
    fieldset.to_windowed_arrays()
    fieldset.add_context("surface", surface_depth_from_dataset(uv))
    return fieldset


def open_streamed_datasets():
    """Lazily open the buffered Copernicus Marine datasets."""
    try:
        import copernicusmarine
    except ImportError as error:
        raise RuntimeError("copernicusmarine must be installed in the same environment as Parcels") from error

    requests = copernicus_open_requests()
    opened = []
    try:
        uv = copernicusmarine.open_dataset(**requests["uv"])
        opened.append(uv)
        vertical = copernicusmarine.open_dataset(**requests["w"])
        opened.append(vertical)
        bathymetry = copernicusmarine.open_dataset(**requests["bathymetry"])
        opened.append(bathymetry)
        return uv, vertical, bathymetry, tuple(opened)
    except Exception:
        for dataset in opened:
            dataset.close()
        raise


def open_fieldset():
    """Open streamed inputs and return the velocity FieldSet and release subset."""
    uv, vertical, bathymetry, opened_datasets = open_streamed_datasets()
    try:
        _check_release_grid_covered_by_velocity(uv, bathymetry)
        fieldset = build_velocity_fieldset(uv, vertical)
        fieldset.add_context("mask", bathymetry["mask"])
        release_bathymetry = bathymetry.sel(
            longitude=slice(RELEASE_LONGITUDE_MIN, RELEASE_LONGITUDE_MAX),
            latitude=slice(RELEASE_LATITUDE_MIN, RELEASE_LATITUDE_MAX),
        )
        return fieldset, release_bathymetry, opened_datasets
    except Exception:
        for dataset in opened_datasets:
            dataset.close()
        raise


# 3. Surface and domain recovery


def KeepInOcean(particles, fieldset):  # pragma: no cover - run by Parcels
    """Return surface-crossing particles to the first resolved depth."""
    through_surface = particles.state == parcels.StatusCode.ErrorThroughSurface
    particles[through_surface].dz = fieldset.surface - particles[through_surface].z
    particles[through_surface].state = parcels.StatusCode.Success


def DeleteOutsideStudyDomain(particles, fieldset):  # pragma: no cover - run by Parcels
    """End trajectories whose advection step would leave the study domain."""
    next_x = particles.x + particles.dx
    next_y = particles.y + particles.dy
    outside = (
        (next_x < STUDY_LONGITUDE_MIN)
        | (next_x > STUDY_LONGITUDE_MAX)
        | (next_y < STUDY_LATITUDE_MIN)
        | (next_y > STUDY_LATITUDE_MAX)
    )
    particles[outside].state = parcels.StatusCode.Delete


# 4. Particle variables, outputs and simulation execution.


def full_release(release):
    """Use all sampled points; particle IDs index this new release only."""
    return {**release, "particle_id": np.arange(len(release["depth"]), dtype=np.int64)}


def particle_class():
    """Create the particle class with the configured spatial precision."""
    return get_default_particle(SPATIAL_DTYPE).add_variable(
        [
            parcels.Variable("release_depth", dtype=SPATIAL_DTYPE, initial=np.nan),
        ]
    )


def RecordDetectorEvents(particles, fieldset):
    """Save detector activations at step start without changing particle data."""
    selected = fieldset.freeze_flagged_indices
    if not selected.size:
        return
    ids = np.asarray(particles.particle_id)[selected]
    values = [np.asarray(getattr(particles, name))[selected] for name in ("t", "x", "y", "z")]
    stream = fieldset.detector_event_stream
    csv.writer(stream).writerows(
        (int(pid), *(float(value) for value in row)) for pid, *row in zip(ids, *values, strict=True)
    )
    stream.flush()


class RecordedParticleFile(parcels.ParticleFile):
    """Retain actual write times, including frames with no surviving particles."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame_times = []

    def write(self, pset, t, indices=None):
        """Write particle data and record the frame time, including empty frames."""
        super().write(pset, t, indices)
        # ParticleSet.execute supplies seconds relative to the field time origin.
        self.frame_times.append(float(t))


def run(output_directory):
    """Write a new run bundle; never overwrite an earlier simulation."""
    if INTEGRATION_DT <= np.timedelta64(0, "s") or OUTPUT_DT != INTEGRATION_DT:
        raise ValueError("This example requires equal, positive integration and output intervals")
    if END_TIME <= RELEASE_TIME or (END_TIME - RELEASE_TIME) % OUTPUT_DT != np.timedelta64(0, "s"):
        raise ValueError("The simulation period must contain a whole number of output intervals")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=False)
    parcels_metadata = {
        "parcels_reference_commit": PARCELS_REFERENCE_COMMIT,
        "parcels_version": parcels.__version__,
        "parcels_commit": "unknown",
    }
    try:
        direct_url = importlib.metadata.distribution("parcels").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        direct_url = None
    if direct_url:
        vcs_info = json.loads(direct_url).get("vcs_info", {})
        if vcs_info.get("vcs") == "git":
            parcels_metadata["parcels_commit"] = vcs_info.get("commit_id") or "unknown"
    manifest = {
        "experiment": EXPERIMENT_NAME,
        "completed": False,
        **parcels_metadata,
        "release_time": str(RELEASE_TIME),
        "end_time": str(END_TIME),
        "integration_timestep_seconds": float(INTEGRATION_DT / np.timedelta64(1, "s")),
        "output_interval_seconds": float(OUTPUT_DT / np.timedelta64(1, "s")),
        "particle_count": BOTTOM_PARTICLE_COUNT,
        "random_seed": RANDOM_SEED,
        "bottom_clearance_m": BOTTOM_CLEARANCE_M,
        "view_bounds": [RELEASE_LONGITUDE_MIN, RELEASE_LONGITUDE_MAX, RELEASE_LATITUDE_MIN, RELEASE_LATITUDE_MAX],
        "study_bounds": [STUDY_LONGITUDE_MIN, STUDY_LONGITUDE_MAX, STUDY_LATITUDE_MIN, STUDY_LATITUDE_MAX],
        "inputs": copernicus_open_requests(),
        "event_meaning": "Detector activation at step start; not proof of correction success",
    }
    manifest_path = output_directory / "run.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    fieldset, bathymetry, opened_datasets = open_fieldset()
    try:
        release = full_release(select_bottom_release_points(bathymetry, particle_count=BOTTOM_PARTICLE_COUNT))
        particles = parcels.ParticleSet(
            fieldset=fieldset,
            pclass=particle_class(),
            x=release["longitude"],
            y=release["latitude"],
            z=release["depth"],
            t=RELEASE_TIME,
            particle_ids=release["particle_id"],
            release_depth=release["depth"],
        )
        # Save only the two-dimensional background already used for this release.
        background = bathymetry[["deptho"]].assign(surface_mask=bathymetry["mask"].isel(depth=0, drop=True)).load()
        background.to_netcdf(output_directory / "bathymetry.nc")
        with (output_directory / "detector_events.csv").open("x", newline="") as stream:
            csv.writer(stream).writerow(["particle_id", "t", "x", "y", "z"])
            fieldset.add_context("detector_event_stream", stream)
            with RecordedParticleFile(output_directory / "trajectories.parquet", outputdt=OUTPUT_DT) as output:
                output.metadata.update(
                    {"experiment": EXPERIMENT_NAME, **parcels_metadata, "velocity_interpolator": "XPartialslip"}
                )
                print(f"{EXPERIMENT_NAME}: {len(particles)} particles, {RELEASE_TIME} to {END_TIME}", flush=True)
                particles.execute(
                    kernels=[
                        parcels.kernels.AdvectionRK4_3D,
                        FreezeDetector,
                        RecordDetectorEvents,
                        FreezeHandler,
                        KeepInOcean,
                        DeleteOutsideStudyDomain,
                    ],
                    endtime=END_TIME,
                    dt=INTEGRATION_DT,
                    output_file=output,
                )
        manifest["frame_times_seconds"] = output.frame_times
        manifest["sha256"] = {}
        for name in ("trajectories.parquet", "detector_events.csv", "bathymetry.nc"):
            with (output_directory / name).open("rb") as stream:
                manifest["sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest["completed"] = True
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Saved run: {output_directory.resolve()}", flush=True)
    finally:
        for dataset in opened_datasets:
            dataset.close()


def main():
    """Parse the output path and run the RK4 simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="New results directory (must not already exist)"
    )
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
