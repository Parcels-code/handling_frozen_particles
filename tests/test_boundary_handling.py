"""Offline boundary and fallback checks with native Parcels advection."""

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import parcels
from parcels._core.mesh import FlatMesh
from parcels._core.particle import get_default_particle
from parcels._core.warnings import FieldEvalWarning
from parcels._datasets.structured.generated import simple_UV_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# These cases deliberately sample outside the grid; retain handler warnings.
pytestmark = pytest.mark.filterwarnings("ignore::parcels._core.warnings.FieldEvalWarning")


def setup(rk, x=(1.8,), y=None, z=None, add_freeze_flag=True):
    detector = importlib.import_module("src.freeze_detector")
    handler = importlib.import_module(f"src.freeze_handler_rk{rk}")
    ds = simple_UV_dataset(n_times=2, nz=4, ny=4, nx=4, maxdepth=3.0, mesh_str="flat")
    ds = ds.assign_coords(
        lon=("XG", np.arange(4.0)),
        lat=("YG", np.arange(4.0)),
        time=("time", np.array(["2000-01-01", "2000-01-01T00:00:02"], dtype="datetime64[ns]"), {"axis": "T"}),
    )
    ds["U"].data[:] = (
        np.array([0.5, 16.5])[:, None, None, None] * [1, 1, 0, 0] if rk == 2 else np.array([6.0, 6.0, 0.0, 0.0])
    )
    ds["V"].data[:] = 0.0
    ds["W"] = ds["V"].copy(deep=True)
    mask = np.ones((4, 4, 4), dtype=np.uint8)
    mask[:, :, 2:] = 0
    ds["mask"] = xr.DataArray(mask, dims=("depth", "YG", "XG"))
    fs = parcels.FieldSet.from_sgrid_conventions(ds, mesh=FlatMesh())
    pclass = get_default_particle(np.float64)
    if add_freeze_flag:
        pclass = pclass.add_variable(detector.FreezeFlag)
    p = parcels.ParticleSet(
        fs,
        pclass=pclass,
        x=x,
        y=np.full(len(x), 0.5) if y is None else y,
        z=np.full(len(x), 0.5) if z is None else z,
        t=np.datetime64("2000-01-01"),
    )
    p.dt[:] = 1.0
    p.dx[:] = 0.3
    return detector, handler, fs, p


@pytest.mark.parametrize("rk", [2, 4])
def test_static_mask_is_field_on_velocity_grid_and_preserves_cell_types(rk):
    detector, _, fs, p = setup(rk)
    assert isinstance(fs.mask, parcels.Field)
    assert fs.mask.grid is fs.U.grid
    assert fs.mask.data.dims == ("mockT", "depth", "YG", "XG")
    assert fs.mask.data.shape == (1, 4, 4, 4)
    assert fs.mask.time_interval is None
    assert fs.U.time_interval is not None

    fs.to_windowed_arrays()
    detector.FreezeDetector(p, fs)
    expected = np.full((3, 3, 3), 255, dtype=np.uint8)
    expected[:, :, 0] = detector.WET
    expected[:, :, 1] = detector.MIXED
    expected[:, :, 2] = detector.NON_WET
    np.testing.assert_array_equal(fs.freeze_cell_type, expected.ravel())
    np.testing.assert_array_equal(
        detector.cell_types(fs, [0.5, 1.5, 2.5], [0.5] * 3, [0.5] * 3),
        [detector.WET, detector.MIXED, detector.NON_WET],
    )


def test_detector_requires_mask_field():
    detector, _, fs, p = setup(2)
    del fs._fields["mask"]
    with pytest.raises(AttributeError, match="FieldSet.*parcels.Field.*mask"):
        detector.FreezeDetector(p, fs)


def test_detector_rejects_mask_stored_as_context():
    detector, _, fs, p = setup(2)
    mask = fs.mask.data.isel(mockT=0).rename({"YG": "latitude", "XG": "longitude"})
    del fs._fields["mask"]
    fs.add_context("mask", mask)
    with pytest.raises(TypeError, match="mask.*parcels.Field"):
        detector.FreezeDetector(p, fs)


def test_detector_rejects_dynamic_mask_field():
    detector, _, fs, p = setup(2)
    dynamic_mask = fs.U.data.copy(data=np.ones_like(fs.U.data, dtype=np.uint8)).rename("mask")
    dynamic_dataset = fs.U.model.data.drop_vars("mask").drop_dims("mockT").assign(mask=dynamic_mask)
    dynamic_fieldset = parcels.FieldSet.from_sgrid_conventions(
        dynamic_dataset, mesh=FlatMesh()
    )
    fs._fields["mask"] = dynamic_fieldset.mask
    with pytest.raises(ValueError, match="static.*one time level"):
        detector.FreezeDetector(p, fs)


def test_detector_rejects_incompatible_mask_grid():
    detector, _, fs, p = setup(2)
    _, _, other_fs, _ = setup(2)
    other_fs.mask.grid.lon[:] += 0.25
    fs._fields["mask"] = other_fs.mask
    with pytest.raises(ValueError, match="mask grid.*velocity grid"):
        detector.FreezeDetector(p, fs)


def test_detector_rejects_wrong_mask_shape(monkeypatch):
    detector, _, fs, p = setup(2)
    field_type = type(fs.mask)
    original = field_type.data

    def shortened_data(field):
        data = original.fget(field)
        return data[:, :-1] if field.name == "mask" else data

    monkeypatch.setattr(field_type, "data", property(shortened_data))
    with pytest.raises(ValueError, match="mask data shape"):
        detector.FreezeDetector(p, fs)


def test_detector_rejects_nonbinary_mask_field():
    detector, _, fs, p = setup(2)
    fs.mask.data.values[0, 0, 0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        detector.FreezeDetector(p, fs)


def test_freeze_flag_declaration_is_boolean_internal_state():
    detector = importlib.import_module("src.freeze_detector")
    variable = detector.FreezeFlag
    assert variable.name == "freeze_flag"
    assert variable.dtype == np.dtype(np.bool_)
    assert variable.initial is False
    assert variable.to_write is False

    pclass = get_default_particle(np.float64).add_variable(variable)
    with pytest.raises(ValueError, match="Variable name already exists: freeze_flag"):
        pclass.add_variable(variable)


def test_detector_adds_freeze_flag_variable():
    detector, _, fs, p = setup(2)
    particles = parcels.ParticleSet(
        fs,
        pclass=get_default_particle(np.float64),
        x=p.x.copy(),
        y=p.y.copy(),
        z=p.z.copy(),
        t=np.datetime64("2000-01-01"),
    )
    particles.dx[:] = p.dx

    detector.FreezeDetector(particles[np.ones(len(particles), dtype=bool)], fs)

    np.testing.assert_array_equal(particles.freeze_flag, [True])


@pytest.mark.parametrize("rk", [2, 4])
def test_outside_positions_do_not_hide_other_detections(rk):
    detector, _, fs, p = setup(rk, x=[-0.1, 1.8, 3.1, 1.8, 1.8])
    p.dx[:] = [0.3, 0.3, 0.3, 2.0, 0.3]
    p.state[4] = parcels.StatusCode.ErrorOutOfBounds
    before = {key: np.asarray(getattr(p, key)).copy() for key in ("x", "dx", "state", "ei")}
    detector.FreezeDetector(p, fs)
    np.testing.assert_array_equal(p.freeze_flag, [False, True, False, False, False])
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(p, key), value)
    detector.FreezeDetector(p[np.array([True, True, False, True, False])], fs)
    np.testing.assert_array_equal(p.freeze_flag, [False, True, False, False, False])


@pytest.mark.parametrize("rk", [2, 4])
def test_classifier_distinguishes_all_six_exits_from_dry_cells(rk):
    detector, _, fs, p = setup(rk)
    detector.FreezeDetector(p, fs)
    result = detector.cell_types(
        fs,
        [-0.1, 3.1, 0.5, 0.5, 0.5, 0.5, 2.5],
        [0.5, 0.5, -0.1, 3.1, 0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5, 0.5, -0.1, 3.1, 0.5],
    )
    np.testing.assert_array_equal(result, [detector.OUTSIDE] * 6 + [detector.NON_WET])


@pytest.mark.parametrize("rk", [2, 4])
def test_failed_boundary_correction_keeps_original_and_continues(rk, monkeypatch):
    detector, handler, fs, p = setup(rk, x=[1.8, 1.8], z=[0.5, 2.5])
    fs.V.data[:, :2, :, :] = 32.0
    detector.FreezeDetector(p, fs)
    monkeypatch.setattr(handler, "MAX_HALVINGS", 3)
    before = {key: np.asarray(getattr(p, key)).copy() for key in ("x", "y", "z", "t", "state", "ei")}
    with pytest.warns(RuntimeWarning, match="Original displacement retained"):
        handler.FreezeHandler(p, fs)
    np.testing.assert_array_equal([p.dx[0], p.dy[0], p.dz[0]], [0.3, 0.0, 0.0])
    expected = 2 - 0.2 * ((83 / 128) ** 2 * (51 / 128) ** 2 if rk == 2 else (7 / 32) ** 4)
    np.testing.assert_allclose(p.x[1] + p.dx[1], expected, rtol=0, atol=2e-14)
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
        detector.cell_types(fs, [1.8], [0.5], [0.5])
    with pytest.raises(ValueError, match="[Ss]earch"):
        detector.FreezeDetector(p, fs)


@pytest.mark.parametrize("rk", [2, 4])
def test_configuration_errors_remain_visible(rk):
    detector, handler, fs, p = setup(rk)
    detector.FreezeDetector(p, fs)
    p.dt[:] = -1.0
    with pytest.raises(handler.UnresolvedStep, match="positive finite timestep"):
        handler.FreezeHandler(p, fs)
    with pytest.raises(ValueError, match="Non-finite"):
        detector.cell_types(fs, [np.nan], [0.5], [0.5])


@pytest.mark.parametrize("rk", [2, 4])
def test_surface_stage_exit_can_be_resolved_by_smaller_steps(rk, monkeypatch):
    detector, handler, fs, p = setup(rk, z=[0.1])
    detector.FreezeDetector(p, fs)
    fs.U.data[:] = 0.0
    # Exact trajectory: z(t) = 0.1 - t + 3*t**2, always below the surface.
    # The first midpoint proposal at h=0.5 nevertheless has z=-0.15.
    fs.W.data[:] = np.array([-1.0, 11.0])[:, None, None, None]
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
    np.testing.assert_allclose([p.dx[0], p.dy[0], p.dz[0]], [0.0, 0.0, 2.0], rtol=0, atol=2e-14)
    np.testing.assert_array_equal(p.state, [parcels.StatusCode.Success])


@pytest.mark.parametrize("rk", [2, 4])
def test_all_outside_particles_clear_previous_flags(rk):
    detector, _, fs, p = setup(rk)
    detector.FreezeDetector(p, fs)
    np.testing.assert_array_equal(p.freeze_flag, [True])
    p.x[:] = -0.1
    detector.FreezeDetector(p, fs)
    np.testing.assert_array_equal(p.freeze_flag, [False])


@pytest.mark.parametrize("rk", [2, 4])
def test_no_success_particles_clear_previous_flags(rk):
    detector, _, fs, p = setup(rk, x=[1.8, 1.8])
    p.freeze_flag[:] = True
    p.state[:] = parcels.StatusCode.ErrorOutOfBounds
    detector.FreezeDetector(p, fs)
    np.testing.assert_array_equal(p.freeze_flag, [False, False])
