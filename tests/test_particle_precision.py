"""Check detection and correction in the real particle's storage precision."""

import warnings

import numpy as np
import pytest
from test_boundary_handling import setup

import parcels
from parcels._core.particle import get_default_particle


def precision_case(rk, axis="x", dtype=np.float32, displacement_dtype=None):
    detector, handler, fs, _ = setup(rk)
    for field in (fs.U, fs.V, fs.W):
        field.data[:] = 0.0
    # Mixed cell (1, 2), dry cells to its left; native full steps enter dry cells.
    spatial = np.array([0.0, 0.0, 1.0, 1.0])
    shape = [1, 1, 1, 1]
    dimension = {"x": 3, "y": 2, "z": 1}[axis]
    shape[dimension] = 4
    velocity = (
        -np.array([0.5, 16.5])[:, None, None, None] * spatial.reshape(shape)
        if rk == 2
        else -6.0 * spatial.reshape(shape)
    )
    getattr(fs, {"x": "U", "y": "V", "z": "W"}[axis]).data[:] = velocity
    fs.mask.data.values[:] = 1
    dry = [slice(None)] * 3
    dry[dimension - 1] = slice(0, 2)
    fs.mask.data.values[(0, *dry)] = 0
    pclass = get_default_particle(dtype)
    if displacement_dtype is not None:
        for variable in pclass.variables:
            if variable.name in ("dx", "dy", "dz"):
                variable.dtype = np.dtype(displacement_dtype)
    xyz = {name: np.full(3, 0.5) for name in "xyz"}
    xyz[axis] = [np.nextafter(np.float32(1), np.float32(2)), 1.125, 1.125]
    pclass = pclass.add_variable(detector.FreezeFlag)
    p = parcels.ParticleSet(fs, pclass=pclass, **xyz, t=np.datetime64("2000-01-01"))
    p.dt[:] = 1.0
    return detector, handler, fs, p


@pytest.mark.parametrize("rk", [2, 4])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize(
    "coordinate_dtype,displacement_dtype",
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.float32, np.float64),
        (np.float64, np.float32),
    ],
)
def test_detector_matches_stored_endpoint_near_internal_face(rk, axis, coordinate_dtype, displacement_dtype):
    detector, _, fs, _ = precision_case(rk, axis)
    shape = [1, 1, 1, 1]
    shape[{"x": 3, "y": 2, "z": 1}[axis]] = 4
    getattr(fs, {"x": "U", "y": "V", "z": "W"}[axis]).data[:] = np.array([0.0, 0.0, -1.0, -1.0]).reshape(shape)
    # Give the other axes a different precision to catch a shared-dtype assumption.
    pclass = get_default_particle(np.float64 if coordinate_dtype == np.float32 else np.float32)
    for variable in pclass.variables:
        if variable.name == axis:
            variable.dtype = np.dtype(coordinate_dtype)
        elif variable.name == "d" + axis:
            variable.dtype = np.dtype(displacement_dtype)
    xyz = {name: [0.5, 0.5, 0.5] for name in "xyz"}
    xyz[axis] = [np.nextafter(np.float32(1), np.float32(2)), 1.125, 1.125]
    pclass = pclass.add_variable(detector.FreezeFlag)
    p = parcels.ParticleSet(fs, pclass=pclass, **xyz, t=np.datetime64("2000-01-01"))
    p.dt[:] = 1.0
    view = p[np.array([True, False, True])]
    native = getattr(parcels.kernels, f"AdvectionRK{rk}_3D")
    native(view, fs)
    before = {
        name: np.asarray(getattr(p, name)).copy()
        for name in ("x", "y", "z", "dx", "dy", "dz", "t", "dt", "state", "ei")
    }
    detector.FreezeDetector(view, fs)

    # Native execution independently supplies the endpoint actually stored by Parcels.
    baseline = parcels.ParticleSet(fs, pclass=pclass, **xyz, t=np.datetime64("2000-01-01"))
    baseline.execute(native, runtime=1.0, dt=1.0, verbose_progress=False)
    if coordinate_dtype == np.float32:
        assert getattr(baseline, axis)[0] == 1.0
        expected_cells = [detector.NON_WET, detector.MIXED, detector.MIXED]
        expected_flags = [True, False]
    else:
        assert getattr(baseline, axis)[0] > 1.0
        expected_cells = [detector.MIXED] * 3
        expected_flags = [False, False]
    np.testing.assert_array_equal(detector.cell_types(fs, baseline.x, baseline.y, baseline.z), expected_cells)
    np.testing.assert_array_equal(view.freeze_flag, expected_flags)
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(p, name), values)


@pytest.mark.parametrize("rk", [2, 4])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_rounded_dry_correction_warns_without_affecting_other_particles(rk, axis):
    detector, handler, fs, p = precision_case(rk, axis)
    # Exercise the local indices supplied by the normal Parcels kernel loop.
    view = p[np.array([True, False, True])]
    getattr(parcels.kernels, f"AdvectionRK{rk}_3D")(view, fs)
    detector.FreezeDetector(view, fs)
    np.testing.assert_array_equal(view.freeze_flag, [True, True])
    before = {
        name: np.asarray(getattr(p, name)).copy()
        for name in ("x", "y", "z", "dx", "dy", "dz", "t", "dt", "state", "ei")
    }
    with pytest.warns(RuntimeWarning, match="Rounded final endpoint") as caught:
        handler.FreezeHandler(view, fs)
    assert len(caught) == 1
    for name in ("dx", "dy", "dz"):
        np.testing.assert_array_equal(getattr(p, name)[:2], before[name][:2])
    for name in ("x", "y", "z", "t", "dt", "state", "ei"):
        np.testing.assert_array_equal(getattr(p, name), before[name])
    assert getattr(p, "d" + axis)[2] != before["d" + axis][2]
    endpoint = [getattr(p, a)[2] + getattr(p, "d" + a)[2] for a in "xyz"]
    np.testing.assert_array_equal(detector.cell_types(fs, *endpoint), [detector.MIXED])


@pytest.mark.parametrize("rk", [2, 4])
@pytest.mark.parametrize(
    "coordinate_dtype,displacement_dtype",
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.float32, np.float64),
        (np.float64, np.float32),
    ],
)
def test_final_check_matches_actual_parcels_position_update(rk, coordinate_dtype, displacement_dtype, monkeypatch):
    detector, handler, fs, p = precision_case(rk, dtype=coordinate_dtype, displacement_dtype=displacement_dtype)
    # Retain the well-resolved particle so that a correction must succeed.
    p = parcels.ParticleSet(fs, pclass=p._pclass, x=[1.125], y=[0.5], z=[0.5], t=np.datetime64("2000-01-01"))
    checked = []
    classify = handler.cell_types

    def observed_classification(fieldset, x, y, z):
        checked.append(np.array([x, y, z], dtype=np.float64).reshape(3).copy())
        return classify(fieldset, x, y, z)

    monkeypatch.setattr(handler, "cell_types", observed_classification)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p.execute(
            [getattr(parcels.kernels, f"AdvectionRK{rk}_3D"), detector.FreezeDetector, handler.FreezeHandler],
            runtime=1.0,
            dt=1.0,
            verbose_progress=False,
        )
    assert not caught
    assert checked
    actual = np.array([p.x[0], p.y[0], p.z[0]], dtype=np.float64)
    np.testing.assert_array_equal(checked[-1], actual)
    np.testing.assert_array_equal(detector.cell_types(fs, *actual), [detector.MIXED])
    np.testing.assert_array_equal(p.t, [1.0])


@pytest.mark.parametrize("rk", [2, 4])
def test_each_axis_uses_its_own_storage_precision(rk, monkeypatch):
    detector, handler, fs, _ = precision_case(rk)
    fs.V.data[:] = 0.0314159
    fs.W.data[:] = 0.0271828
    pclass = get_default_particle(np.float64)
    dtypes = {"x": np.float32, "dx": np.float64, "y": np.float64, "dy": np.float32, "z": np.float32, "dz": np.float32}
    for variable in pclass.variables:
        if variable.name in dtypes:
            variable.dtype = np.dtype(dtypes[variable.name])
    pclass = pclass.add_variable(detector.FreezeFlag)
    p = parcels.ParticleSet(fs, pclass=pclass, x=[1.125], y=[0.5], z=[0.5], t=np.datetime64("2000-01-01"))
    checked = []
    classify = handler.cell_types

    def observed_classification(fieldset, x, y, z):
        checked.append(np.array([x, y, z], dtype=np.float64).reshape(3).copy())
        return classify(fieldset, x, y, z)

    monkeypatch.setattr(handler, "cell_types", observed_classification)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p.execute(
            [getattr(parcels.kernels, f"AdvectionRK{rk}_3D"), detector.FreezeDetector, handler.FreezeHandler],
            runtime=1.0,
            dt=1.0,
            verbose_progress=False,
        )
    assert not caught
    assert checked
    actual = np.array([p.x[0], p.y[0], p.z[0]], dtype=np.float64)
    np.testing.assert_array_equal(checked[-1], actual)
    np.testing.assert_array_equal(detector.cell_types(fs, *actual), [detector.MIXED])
    assert p.y[0] > 0.5 and p.z[0] > 0.5
    for name, dtype in dtypes.items():
        assert getattr(p, name).dtype == np.dtype(dtype)


@pytest.mark.parametrize("rk", [2, 4])
def test_float64_near_face_is_still_accepted(rk):
    detector, handler, fs, p = precision_case(rk, dtype=np.float64)
    native = getattr(parcels.kernels, f"AdvectionRK{rk}_3D")
    native(p, fs)
    detector.FreezeDetector(p, fs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        handler.FreezeHandler(p, fs)
    assert not caught
    np.testing.assert_array_equal(detector.cell_types(fs, p.x + p.dx, p.y + p.dy, p.z + p.dz), [detector.MIXED] * 3)
    assert p.x[0] + p.dx[0] > 1.0


@pytest.mark.parametrize("rk", [2, 4])
def test_default_particle_execute_reports_rounding_failure(rk):
    detector, handler, fs, _ = precision_case(rk)
    x = np.nextafter(np.float32(1), np.float32(2))
    pclass = parcels.Particle.add_variable(detector.FreezeFlag)
    p = parcels.ParticleSet(fs, pclass=pclass, x=[x], y=[0.5], z=[0.5], t=np.datetime64("2000-01-01"))
    baseline = parcels.ParticleSet(fs, pclass=pclass, x=[x], y=[0.5], z=[0.5], t=np.datetime64("2000-01-01"))
    native = getattr(parcels.kernels, f"AdvectionRK{rk}_3D")
    baseline.execute(native, runtime=1.0, dt=1.0, verbose_progress=False)
    with pytest.warns(RuntimeWarning, match="Original displacement retained"):
        p.execute([native, detector.FreezeDetector, handler.FreezeHandler], runtime=1.0, dt=1.0, verbose_progress=False)
    for name in ("x", "y", "z", "t", "state"):
        np.testing.assert_array_equal(getattr(p, name), getattr(baseline, name))
