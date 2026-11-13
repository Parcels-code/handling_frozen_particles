"""Offline boundary and fallback checks with native Parcels advection."""

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import parcels
import pytest
import xarray as xr
from parcels._core.mesh import FlatMesh
from parcels._core.particle import get_default_particle
from parcels._core.warnings import FieldEvalWarning
from parcels._datasets.structured.generated import simple_UV_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# These cases deliberately sample outside the grid; retain handler warnings.
pytestmark = pytest.mark.filterwarnings("ignore::parcels._core.warnings.FieldEvalWarning")


def setup(rk, x=(1.8,), y=None, z=None):
    detector = importlib.import_module("freeze_detector.freeze_detector")
    handler = importlib.import_module(f"freeze_handler.freeze_handler_rk{rk}")
    ds = simple_UV_dataset(n_times=2, nz=4, ny=4, nx=4, maxdepth=3., mesh_str="flat")
    ds = ds.assign_coords(
        lon=("XG", np.arange(4.)), lat=("YG", np.arange(4.)),
        time=("time", np.array(["2000-01-01", "2000-01-01T00:00:02"],
                              dtype="datetime64[ns]"), {"axis": "T"}),
    )
    ds["U"].data[:] = (np.array([.5, 16.5])[:, None, None, None] * [1, 1, 0, 0]
                       if rk == 2 else np.array([6., 6., 0., 0.]))
    ds["V"].data[:] = 0.
    ds["W"] = ds["V"].copy(deep=True)
    fs = parcels.FieldSet.from_sgrid_conventions(ds, mesh=FlatMesh())
    mask = np.ones((4, 4, 4), dtype=np.uint8)
    mask[:, :, 2:] = 0
    fs.add_context("mask", xr.DataArray(mask, dims=("depth", "latitude", "longitude"),
        coords={"depth": fs.U.grid.depth, "latitude": fs.U.grid.lat, "longitude": fs.U.grid.lon}))
    p = parcels.ParticleSet(fs, pclass=get_default_particle(np.float64), x=x,
        y=np.full(len(x), .5) if y is None else y,
        z=np.full(len(x), .5) if z is None else z, t=np.datetime64("2000-01-01"))
    p.dt[:] = 1.
    p.dx[:] = .3
    return detector, handler, fs, p


@pytest.mark.parametrize("rk", [2, 4])
def test_outside_positions_do_not_hide_other_detections(rk):
    detector, _, fs, p = setup(rk, x=[-.1, 1.8, 3.1, 1.8, 1.8])
    p.dx[:] = [.3, .3, .3, 2., .3]
    p.state[4] = parcels.StatusCode.ErrorOutOfBounds
    before = {key: np.asarray(getattr(p, key)).copy() for key in ("x", "dx", "state", "ei")}
    detector.FreezeDetector(p, fs)
    np.testing.assert_array_equal(fs.freeze_flagged_indices, [1])
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(p, key), value)
    detector.FreezeDetector(p[np.array([True, True, False, True, False])], fs)
    np.testing.assert_array_equal(fs.freeze_flagged_indices, [1])


@pytest.mark.parametrize("rk", [2, 4])
def test_classifier_distinguishes_all_six_exits_from_dry_cells(rk):
    detector, _, fs, p = setup(rk)
    detector.FreezeDetector(p, fs)
    result = detector.cell_types(fs,
        [-.1, 3.1, .5, .5, .5, .5, 2.5],
        [.5, .5, -.1, 3.1, .5, .5, .5],
        [.5, .5, .5, .5, -.1, 3.1, .5])
    np.testing.assert_array_equal(result, [detector.OUTSIDE]*6 + [detector.NON_WET])


@pytest.mark.parametrize("rk", [2, 4])
def test_failed_boundary_correction_keeps_original_and_continues(rk, monkeypatch):
    detector, handler, fs, p = setup(rk, x=[1.8, 1.8], z=[.5, 2.5])
    fs.V.data[:, :2, :, :] = 32.
    detector.FreezeDetector(p, fs)
    monkeypatch.setattr(handler, "MAX_HALVINGS", 3)
    before = {key: np.asarray(getattr(p, key)).copy() for key in ("x", "y", "z", "t", "state", "ei")}
    with pytest.warns(RuntimeWarning, match="Original displacement retained"):
        handler.FreezeHandler(p, fs)
    np.testing.assert_array_equal([p.dx[0], p.dy[0], p.dz[0]], [.3, 0., 0.])
    expected = 2 - .2 * ((83/128)**2*(51/128)**2 if rk == 2 else (7/32)**4)
    np.testing.assert_allclose(p.x[1]+p.dx[1], expected, rtol=0, atol=2e-14)
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(p, key), value)


@pytest.mark.parametrize("rk", [2, 4])
def test_grid_search_failures_are_not_treated_as_exits(rk, monkeypatch):
    from parcels._core.index_search import GRID_SEARCH_ERROR
    detector, _, fs, p = setup(rk)
    detector.FreezeDetector(p, fs)
    original = type(fs.U.grid).search

    def failed_search(self, *args, **kwargs):
        found = original(self, *args, **kwargs)
        found["X"]["index"][:] = GRID_SEARCH_ERROR
        return found

    monkeypatch.setattr(type(fs.U.grid), "search", failed_search)
    with pytest.raises(ValueError, match="[Ss]earch"):
        detector.cell_types(fs, [1.8], [.5], [.5])
    with pytest.raises(ValueError, match="[Ss]earch"):
        detector.FreezeDetector(p, fs)


@pytest.mark.parametrize("rk", [2, 4])
def test_configuration_errors_remain_visible(rk):
    detector, handler, fs, p = setup(rk)
    detector.FreezeDetector(p, fs)
    p.dt[:] = -1.
    with pytest.raises(handler.UnresolvedStep, match="positive finite timestep"):
        handler.FreezeHandler(p, fs)
    with pytest.raises(ValueError, match="Non-finite"):
        detector.cell_types(fs, [np.nan], [.5], [.5])


@pytest.mark.parametrize("rk", [2, 4])
def test_surface_stage_exit_can_be_resolved_by_smaller_steps(rk, monkeypatch):
    detector, handler, fs, p = setup(rk, z=[.1])
    detector.FreezeDetector(p, fs)
    fs.U.data[:] = 0.
    # Exact trajectory: z(t) = 0.1 - t + 3*t**2, always below the surface.
    # The first midpoint proposal at h=0.5 nevertheless has z=-0.15.
    fs.W.data[:] = np.array([-1., 11.])[:, None, None, None]
    name = f"AdvectionRK{rk}_3D"
    native = getattr(parcels.kernels, name)
    trial_states = []

    def observed_native(trial, fieldset):
        native(trial, fieldset)
        trial_states.append(int(trial.state[0]))

    monkeypatch.setattr(parcels.kernels, name, observed_native)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        handler.FreezeHandler(p, fs)
    assert parcels.StatusCode.ErrorThroughSurface in trial_states
    assert trial_states[-1] == parcels.StatusCode.Success
    assert all(issubclass(w.category, FieldEvalWarning) for w in caught)
    np.testing.assert_allclose([p.dx[0], p.dy[0], p.dz[0]], [0., 0., 2.], rtol=0, atol=2e-14)
    np.testing.assert_array_equal(p.state, [parcels.StatusCode.Success])


@pytest.mark.parametrize("rk", [2, 4])
def test_all_outside_particles_clear_previous_flags(rk):
    detector, _, fs, p = setup(rk)
    detector.FreezeDetector(p, fs)
    np.testing.assert_array_equal(fs.freeze_flagged_indices, [0])
    p.x[:] = -.1
    detector.FreezeDetector(p, fs)
    assert fs.freeze_flagged_indices.size == 0
