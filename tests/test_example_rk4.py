"""Check example logging, output association and rendering with small offline fields."""

import csv
import hashlib
import importlib
import importlib.metadata
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xarray as xr
from test_boundary_handling import setup

import parcels


def example():
    return importlib.import_module("examples.simulation_rk4")


def renderer():
    return importlib.import_module("examples.animate")


def test_observer_records_stable_ids_and_start_positions_without_mutation():
    sim = example()
    detector, _, fs, p = setup(4, x=[1.8, 1.8, 1.8])
    p.particle_id[:] = [101, 205, 900]
    p.t[:] = 12.0
    stream = io.StringIO()
    fs.add_context("detector_event_stream", stream)
    view = p[np.array([False, True, True])]
    detector.FreezeDetector(view, fs)
    before = {
        name: np.asarray(getattr(p, name)).copy() for name in ("x", "y", "z", "dx", "dy", "dz", "t", "state", "ei")
    }
    sim.RecordDetectorEvents(view, fs)
    sim.RecordDetectorEvents(view, fs)
    rows = list(csv.reader(io.StringIO(stream.getvalue())))
    assert [int(row[0]) for row in rows] == [205, 900, 205, 900]
    assert [float(v) for v in rows[0][1:]] == [12.0, 1.8, 0.5, 0.5]
    for name, expected in before.items():
        np.testing.assert_array_equal(getattr(p, name), expected)
    fs.freeze_flagged_indices = np.array([], dtype=np.int64)
    sim.RecordDetectorEvents(view, fs)
    assert len(list(csv.reader(io.StringIO(stream.getvalue())))) == 4


def test_observed_execute_matches_unobserved_positions(tmp_path):
    sim = example()
    detector, handler, fs, p = setup(4)
    _, _, _, baseline = setup(4)
    fs.add_context("detector_event_stream", io.StringIO())
    base_chain = [parcels.kernels.AdvectionRK4_3D, detector.FreezeDetector, handler.FreezeHandler]
    baseline.execute(base_chain, runtime=1.0, dt=1.0, verbose_progress=False)
    with parcels.ParticleFile(tmp_path / "trajectory.parquet", outputdt=1.0) as output:
        p.execute(
            [*base_chain[:2], sim.RecordDetectorEvents, base_chain[2]],
            runtime=1.0,
            dt=1.0,
            output_file=output,
            verbose_progress=False,
        )
    for name in ("x", "y", "z", "dx", "dy", "dz", "t", "state"):
        np.testing.assert_array_equal(getattr(p, name), getattr(baseline, name))
    rows = list(csv.reader(io.StringIO(fs.detector_event_stream.getvalue())))
    assert len(rows) == 1
    assert [float(v) for v in rows[0][1:]] == [0.0, 1.8, 0.5, 0.5]


def test_run_refuses_existing_output_before_opening_inputs(tmp_path, monkeypatch):
    sim = example()

    def unexpected():
        pytest.fail("Existing output must be rejected before network access")

    monkeypatch.setattr(sim, "open_fieldset", unexpected)
    with pytest.raises(FileExistsError):
        sim.run(tmp_path)


def make_bundle(path):
    """Three saved hours: ID 20 disappears after its recorded activation."""
    path.mkdir()
    schema = pa.schema(
        [
            pa.field("particle_id", pa.int64()),
            pa.field(
                "t", pa.float64(), metadata={"units": "seconds since 2025-01-01 00:00:00", "calendar": "standard"}
            ),
            pa.field("x", pa.float64()),
            pa.field("y", pa.float64()),
            pa.field("z", pa.float64()),
        ]
    )
    with pq.ParquetWriter(path / "trajectories.parquet", schema) as writer:
        for t, ids, x in [(0.0, [10, 20], [1.5, 1.8]), (3600.0, [10], [1.6]), (7200.0, [10], [1.7])]:
            writer.write_table(
                pa.Table.from_pydict(
                    {"particle_id": ids, "t": [t] * len(ids), "x": x, "y": [1.5] * len(ids), "z": [1.0] * len(ids)},
                    schema=schema,
                )
            )
    (path / "detector_events.csv").write_text("particle_id,t,x,y,z\n20,0,1.8,1.5,1\n10,3600,1.6,1.5,1\n")
    xr.Dataset(
        {
            "deptho": (("latitude", "longitude"), [[0.0, 0.0, 0.0], [0.0, 100.0, 200.0], [0.0, 200.0, 400.0]]),
            "surface_mask": (("latitude", "longitude"), [[0, 0, 0], [0, 1, 1], [0, 1, 1]]),
        },
        coords={"longitude": [1.0, 2.0, 3.0], "latitude": [1.0, 2.0, 3.0]},
    ).to_netcdf(path / "bathymetry.nc")
    fingerprints = {}
    for name in ("trajectories.parquet", "detector_events.csv", "bathymetry.nc"):
        with (path / name).open("rb") as stream:
            fingerprints[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (path / "run.json").write_text(
        json.dumps(
            {
                "completed": True,
                "output_interval_seconds": 3600.0,
                "release_time": "2025-01-01T00:00:00",
                "end_time": "2025-01-01T02:00:00",
                "frame_times_seconds": [0.0, 3600.0, 7200.0],
                "sha256": fingerprints,
                "view_bounds": [1.0, 3.0, 1.0, 3.0],
                "experiment": "RK4 synthetic check",
            }
        )
    )
    return path


def test_event_alignment_keeps_deleted_particles_and_repeated_activations(tmp_path):
    anim = renderer()
    path = make_bundle(tmp_path / "run")
    with (path / "detector_events.csv").open("a") as stream:
        stream.write("10,0,1.5,1.5,1\n")
    pf = pq.ParquetFile(path / "trajectories.parquet")
    times = anim.read_hourly_times(pf)
    events = anim.load_events(path / "detector_events.csv", pf, times)
    assert [e["particle_id"] for e in events] == [20, 10, 10]
    assert [e["frame"] for e in events] == [0, 0, 1]
    fig, _, scene, _, _ = anim.create_scene(events, path / "bathymetry.nc", [1.0, 3.0, 1.0, 3.0])
    try:
        scene.update(0, np.array([[1.5, 1.5], [1.8, 1.5]]))
        assert len(scene.red.get_offsets()) == 2
        scene.update(2, np.array([[1.7, 1.5]]))
        assert len(scene.red.get_offsets()) == 3
        assert len(scene.cyan.get_offsets()) == 1
        np.testing.assert_array_equal(scene.red.get_sizes(), scene.cyan.get_sizes())
    finally:
        anim.plt.close(fig)


@pytest.mark.parametrize("row", ["20,1800,1.8,1.5,1", "20,0,2.1,1.5,1", "999,0,1.8,1.5,1"])
def test_mismatched_events_are_rejected(tmp_path, row):
    anim = renderer()
    path = make_bundle(tmp_path / "run")
    (path / "detector_events.csv").write_text("particle_id,t,x,y,z\n" + row + "\n")
    pf = pq.ParquetFile(path / "trajectories.parquet")
    with pytest.raises(ValueError):
        anim.load_events(path / "detector_events.csv", pf, anim.read_hourly_times(pf))


def test_empty_events_and_surface_mixed_cells(tmp_path):
    anim = renderer()
    path = make_bundle(tmp_path / "run")
    (path / "detector_events.csv").write_text("particle_id,t,x,y,z\n")
    pf = pq.ParquetFile(path / "trajectories.parquet")
    assert anim.load_events(path / "detector_events.csv", pf, anim.read_hourly_times(pf)) == []
    _, _, depth = anim.load_cell_bathymetry(path / "bathymetry.nc")
    assert not np.ma.getmaskarray(depth).any()
    np.testing.assert_array_equal(depth, [[25.0, 75.0], [75.0, 225.0]])


def test_incomplete_run_is_not_animated(tmp_path):
    anim = renderer()
    path = make_bundle(tmp_path / "run")
    (path / "run.json").write_text('{"completed": false}')
    with pytest.raises(ValueError, match="complete"):
        anim.create_animation(path)


@pytest.mark.parametrize("name", ["detector_events.csv", "trajectories.parquet", "bathymetry.nc"])
def test_changed_run_files_are_rejected(tmp_path, name):
    path = make_bundle(tmp_path / "run")
    with (path / name).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        renderer().create_animation(path)


def test_incorrect_configured_time_range_is_rejected(tmp_path):
    path = make_bundle(tmp_path / "run")
    manifest = json.loads((path / "run.json").read_text())
    manifest["end_time"] = "2025-01-01T03:00:00"
    (path / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="time range"):
        renderer().create_animation(path)


def test_last_particle_deletion_keeps_real_output_times_and_events(tmp_path):
    sim, anim = example(), renderer()
    detector, handler, fs, p = setup(4)
    fs.add_context("detector_event_stream", io.StringIO())

    def delete_all(particles, fieldset):
        particles.state[:] = parcels.StatusCode.Delete

    path = tmp_path / "deleted.parquet"
    with sim.RecordedParticleFile(path, outputdt=1.0) as output:
        p.execute(
            [
                parcels.kernels.AdvectionRK4_3D,
                detector.FreezeDetector,
                sim.RecordDetectorEvents,
                handler.FreezeHandler,
                delete_all,
            ],
            runtime=2.0,
            dt=1.0,
            output_file=output,
            verbose_progress=False,
        )
    assert output.frame_times == [0.0, 1.0, 2.0]
    with pq.ParquetFile(path) as pf:
        assert [pf.metadata.row_group(i).num_rows for i in range(3)] == [1, 0, 0]
        np.testing.assert_array_equal(
            anim.read_hourly_times(pf, hour_seconds=1.0, recorded_times=output.frame_times), [0.0, 1.0, 2.0]
        )
        positions, ids = anim.read_frame(pf, 2)
        assert positions.shape == (0, 2) and ids.size == 0
        event_path = tmp_path / "events.csv"
        event_path.write_text("particle_id,t,x,y,z\n" + fs.detector_event_stream.getvalue())
        events = anim.load_events(event_path, pf, output.frame_times)
        assert len(events) == 1
        fig, ax = anim.plt.subplots()
        try:
            scene = anim.DetectorArtists(ax, events)
            scene.update(2, positions)
            assert len(scene.cyan.get_offsets()) == 0
            assert len(scene.red.get_offsets()) == 1
        finally:
            anim.plt.close(fig)


def test_failed_correction_does_not_erase_activation(monkeypatch):
    sim = example()
    detector, handler, fs, p = setup(4)
    fs.add_context("detector_event_stream", io.StringIO())
    detector.FreezeDetector(p, fs)
    sim.RecordDetectorEvents(p, fs)
    monkeypatch.setattr(handler, "MAX_RK4_TRIALS", 0)
    with pytest.warns(RuntimeWarning, match="Original displacement retained"):
        handler.FreezeHandler(p, fs)
    assert len(list(csv.reader(io.StringIO(fs.detector_event_stream.getvalue())))) == 1
    np.testing.assert_array_equal(p.dx, [0.3])


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("installation", ["git", "release", "editable", "unregistered"])
def test_run_writes_consistent_bundle_and_marks_completion(tmp_path, monkeypatch, interrupt, installation):
    sim, anim = example(), renderer()
    installed_commit = "0123456789abcdef0123456789abcdef01234567"
    metadata_path = tmp_path / "parcels.dist-info"
    metadata_path.mkdir()
    if installation == "git":
        (metadata_path / "direct_url.json").write_text(
            json.dumps(
                {
                    "url": "https://github.com/Parcels-code/Parcels.git",
                    "vcs_info": {"vcs": "git", "requested_revision": "main", "commit_id": installed_commit},
                }
            )
        )
    elif installation == "editable":
        (metadata_path / "direct_url.json").write_text(
            json.dumps(
                {
                    "url": tmp_path.as_uri(),
                    "dir_info": {"editable": True},
                }
            )
        )
    installed_distribution = importlib.metadata.distribution

    def distribution(name):
        if name != "parcels":
            return installed_distribution(name)
        if installation == "unregistered":
            raise importlib.metadata.PackageNotFoundError(name)
        return importlib.metadata.PathDistribution(metadata_path)

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)
    monkeypatch.setattr(parcels, "__version__", "4.0.3.dev999")
    _, _, fs, _ = setup(4)
    fs.add_context("surface", 0.0)
    bathymetry = xr.Dataset({"mask": fs.mask, "deptho": (("latitude", "longitude"), np.full((4, 4), 3.0))})
    monkeypatch.setattr(sim, "open_fieldset", lambda: (fs, bathymetry, (bathymetry,)))
    monkeypatch.setattr(
        sim,
        "select_bottom_release_points",
        lambda *args, **kwargs: {"longitude": np.array([1.8]), "latitude": np.array([0.5]), "depth": np.array([0.5])},
    )
    for key, value in {
        "RELEASE_TIME": np.datetime64("2000-01-01"),
        "END_TIME": np.datetime64("2000-01-01T00:00:02"),
        "INTEGRATION_DT": np.timedelta64(1, "s"),
        "OUTPUT_DT": np.timedelta64(1, "s"),
        "BOTTOM_PARTICLE_COUNT": 1,
        "STUDY_LONGITUDE_MIN": 0.0,
        "STUDY_LONGITUDE_MAX": 3.0,
        "STUDY_LATITUDE_MIN": 0.0,
        "STUDY_LATITUDE_MAX": 3.0,
    }.items():
        monkeypatch.setattr(sim, key, value)
    path = tmp_path / "simulation"
    if interrupt:

        def fail(particles, fieldset):
            raise RuntimeError("Interrupted check")

        monkeypatch.setattr(sim, "FreezeHandler", fail)
        with pytest.raises(RuntimeError, match="Interrupted check"):
            sim.run(path)
    else:
        sim.run(path)
    manifest = json.loads((path / "run.json").read_text())
    assert manifest["completed"] is not interrupt
    assert manifest["parcels_reference_commit"] == sim.PARCELS_REFERENCE_COMMIT
    assert manifest["parcels_version"] == "4.0.3.dev999"
    assert manifest["parcels_commit"] == (installed_commit if installation == "git" else "unknown")
    with (path / "detector_events.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) >= 1
    if not interrupt:
        for name, expected in manifest["sha256"].items():
            with (path / name).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
        with pq.ParquetFile(path / "trajectories.parquet") as pf:
            for key in ("parcels_reference_commit", "parcels_version", "parcels_commit"):
                assert pf.schema_arrow.metadata[key.encode()].decode() == manifest[key]
            times = anim.read_hourly_times(pf, hour_seconds=1.0, recorded_times=manifest["frame_times_seconds"])
            np.testing.assert_array_equal(times, [0.0, 1.0, 2.0])
            assert len(anim.load_events(path / "detector_events.csv", pf, times)) >= 1
