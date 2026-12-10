"""Compare combined and separate kernels in the Parcels execution loop."""

import warnings

import numpy as np
import pytest
from test_boundary_handling import setup

import parcels
import src as combined_kernels


@pytest.mark.parametrize("rk", [2, 4])
@pytest.mark.parametrize("case", ["corrected", "unchanged", "exhausted"])
def test_combined_matches_separate_kernels(rk, case, monkeypatch):
    combined = getattr(combined_kernels, f"HandleFrozenParticlesRK{rk}")

    def record(particles, fieldset):
        steps.append(
            {
                name: np.asarray(getattr(particles, name)).copy()
                for name in ("x", "y", "z", "dx", "dy", "dz", "t", "dt", "state", "ei")
            }
        )
        steps[-1]["flagged"] = np.flatnonzero(particles.freeze_flag)

    runs = []
    for use_combined in (False, True):
        detector, handler, fieldset, particles = setup(
            rk, x=[1.8, 1.8], z=[0.5, 2.5], add_freeze_flag=False
        )
        assert "freeze_flag" not in particles._data
        particles.dx[:] = 0.0
        # One particle stays still while the other needs correction.
        fieldset.U.data[:, :2, :, :] = 0.0
        if case == "unchanged":
            fieldset.U.data[:] = 0.0
        elif case == "exhausted":
            monkeypatch.setattr(handler, f"MAX_RK{rk}_TRIALS", 0)

        steps = []

        kernels = [getattr(parcels.kernels, f"AdvectionRK{rk}_3D")]
        kernels += [combined] if use_combined else [detector.FreezeDetector, handler.FreezeHandler]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            particles.execute(kernels + [record], runtime=2.0, dt=1.0, verbose_progress=False)

        assert "freeze_flag" in particles._data
        assert len(steps) == 2
        np.testing.assert_array_equal(steps[0]["flagged"], [] if case == "unchanged" else [1])
        np.testing.assert_array_equal(particles.x[0], 1.8)
        np.testing.assert_array_equal(particles.t, [2.0, 2.0])
        expected_cells = [detector.MIXED, detector.NON_WET if case == "exhausted" else detector.MIXED]
        np.testing.assert_array_equal(
            detector.cell_types(fieldset, particles.x, particles.y, particles.z), expected_cells
        )
        if case == "exhausted":
            assert len(caught) == 1
            assert caught[0].category is RuntimeWarning
            assert "Original displacement retained" in str(caught[0].message)
            np.testing.assert_array_equal(steps[1]["flagged"], [])
        else:
            assert not caught
        runs.append((steps, np.column_stack((particles.x, particles.y, particles.z))))

    separate, wrapped = runs
    for expected, actual in zip(separate[0], wrapped[0], strict=True):
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
    np.testing.assert_array_equal(wrapped[1], separate[1])
