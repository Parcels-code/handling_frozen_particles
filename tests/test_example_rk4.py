"""Check the notebook's event recorder and output times with small offline fields."""

import ast
import csv
import io
import json
import linecache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import xarray as xr
from test_boundary_handling import setup

import parcels


@pytest.fixture(scope="module")
def example():
    """Load the notebook definitions without opening data or running its simulation."""
    path = Path(__file__).resolve().parents[1] / "examples" / "simulation_rk4.ipynb"
    notebook = json.loads(path.read_text())
    names = {"prepare_nodal_mask", "RecordDetectorEvents", "RecordedParticleFile"}
    definitions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                    definitions.append(node)
    assert {node.name for node in definitions} == names
    namespace = {"csv": csv, "np": np, "parcels": parcels}
    module = ast.Module(body=definitions, type_ignores=[])
    source = ast.unparse(module) + "\n"
    filename = "<notebook-example-definitions>"
    # Parcels inspects the Python source of each kernel before execution.
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    exec(compile(source, filename, "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def test_mask_preparation_requires_exact_finite_binary_nodes(example):
    coordinates = {
        "depth": [0.0, 10.0],
        "latitude": [30.0, 31.0],
        "longitude": [125.0, 126.0],
    }
    velocity = xr.DataArray(
        np.ones((1, 2, 2, 2)),
        dims=("time", "depth", "latitude", "longitude"),
        coords={"time": [np.datetime64("2025-01-01")], **coordinates},
    )
    mask = xr.DataArray(
        np.ones((2, 2, 2), dtype=np.uint8),
        dims=("depth", "latitude", "longitude"),
        coords=coordinates,
    )
    prepared = example.prepare_nodal_mask(mask, velocity)
    assert prepared.dims == ("depth", "latitude", "longitude")
    np.testing.assert_array_equal(prepared.values, mask.values)

    with pytest.raises(ValueError, match="missing values"):
        example.prepare_nodal_mask(mask.astype(float).where(mask.depth != 10.0), velocity)
    with pytest.raises(ValueError, match="binary"):
        example.prepare_nodal_mask(mask.where(mask.longitude != 126.0, 2), velocity)
    with pytest.raises(ValueError, match="coordinates.*velocity grid"):
        example.prepare_nodal_mask(mask.assign_coords(longitude=[125.0, 127.0]), velocity)
    with pytest.raises(ValueError, match="strictly increasing"):
        example.prepare_nodal_mask(
            mask.assign_coords(latitude=[31.0, 30.0]),
            velocity.assign_coords(latitude=[31.0, 30.0]),
        )
    with pytest.raises(ValueError, match="dimensions"):
        example.prepare_nodal_mask(mask.isel(depth=0), velocity)


def test_observer_records_stable_ids_and_start_positions_without_mutation(example):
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
    example.RecordDetectorEvents(view, fs)
    example.RecordDetectorEvents(view, fs)
    rows = list(csv.reader(io.StringIO(stream.getvalue())))
    assert [int(row[0]) for row in rows] == [205, 900, 205, 900]
    assert [float(v) for v in rows[0][1:]] == [12.0, 1.8, 0.5, 0.5]
    for name, expected in before.items():
        np.testing.assert_array_equal(getattr(p, name), expected)
    view.freeze_flag[:] = False
    example.RecordDetectorEvents(view, fs)
    assert len(list(csv.reader(io.StringIO(stream.getvalue())))) == 4


def test_observed_execute_matches_unobserved_positions(example, tmp_path):
    detector, handler, fs, p = setup(4)
    _, _, _, baseline = setup(4)
    fs.add_context("detector_event_stream", io.StringIO())
    base_chain = [parcels.kernels.AdvectionRK4_3D, detector.FreezeDetector, handler.FreezeHandler]
    baseline.execute(base_chain, runtime=1.0, dt=1.0, verbose_progress=False)
    with parcels.ParticleFile(tmp_path / "trajectory.parquet", outputdt=1.0) as output:
        p.execute(
            [*base_chain[:2], example.RecordDetectorEvents, base_chain[2]],
            runtime=1.0,
            dt=1.0,
            output_file=output,
            verbose_progress=False,
        )
    assert "freeze_flag" not in pq.ParquetFile(tmp_path / "trajectory.parquet").schema_arrow.names
    for name in ("x", "y", "z", "dx", "dy", "dz", "t", "state"):
        np.testing.assert_array_equal(getattr(p, name), getattr(baseline, name))
    rows = list(csv.reader(io.StringIO(fs.detector_event_stream.getvalue())))
    assert len(rows) == 1
    assert [float(v) for v in rows[0][1:]] == [0.0, 1.8, 0.5, 0.5]


def test_last_particle_deletion_keeps_real_output_times_and_events(example, tmp_path):
    detector, handler, fs, p = setup(4)
    fs.add_context("detector_event_stream", io.StringIO())

    def delete_all(particles, fieldset):
        particles.state[:] = parcels.StatusCode.Delete

    path = tmp_path / "deleted.parquet"
    with example.RecordedParticleFile(path, outputdt=1.0) as output:
        p.execute(
            [
                parcels.kernels.AdvectionRK4_3D,
                detector.FreezeDetector,
                example.RecordDetectorEvents,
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
        assert pf.num_row_groups == 1
        assert pf.metadata.row_group(0).num_rows == 1
    rows = list(csv.reader(io.StringIO(fs.detector_event_stream.getvalue())))
    assert len(rows) == 1
    assert [float(value) for value in rows[0][1:]] == [0.0, 1.8, 0.5, 0.5]


def test_failed_correction_does_not_erase_activation(example, monkeypatch):
    detector, handler, fs, p = setup(4)
    fs.add_context("detector_event_stream", io.StringIO())
    detector.FreezeDetector(p, fs)
    example.RecordDetectorEvents(p, fs)
    monkeypatch.setattr(handler, "MAX_RK4_TRIALS", 0)
    with pytest.warns(RuntimeWarning, match="Original displacement retained"):
        handler.FreezeHandler(p, fs)
    assert len(list(csv.reader(io.StringIO(fs.detector_event_stream.getvalue())))) == 1
    np.testing.assert_array_equal(p.dx, [0.3])
