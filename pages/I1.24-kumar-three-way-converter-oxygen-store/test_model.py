"""Fast checks of model.py for page I1.24 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _new_record(**change):
    """A step from lean to rich gas after 10 s."""
    t = np.arange(0.0, 24.01, 0.2)
    rich = np.clip((t - 10.0) / 0.4, 0.0, 1.0)
    base = {"name": "test", "t": t, "feed_A": 0.0070 + 0.0170 * rich, "feed_O": 0.0150 - 0.0120 * rich,
            "T_in": 700.0, "u": 0.9, "constants": M.Constants(a_c=0.4)}
    return M.Record(**{**base, **change})


def test_groups_and_light_off():
    """A closed form and one turning point against the independent check rows."""
    ref, rtol = _check("NTU_linear_800K")
    assert abs(M.transfer_units(800.0, 1.2) / ref - 1) <= rtol
    ref, rtol = _check("Tin_ignition_green_u1")
    assert abs(M.LightOff().folds()[0] / ref - 1) <= rtol


def test_one_cell_pymrm_against_the_check_value():
    """One fast solve: implicit Euler on the page's step gives the slip at 5 s to 1 %."""
    out = M.step_response([M.Constants(thermal=0.0)], 1, 0.1, M.upwind, t_end=6.0)
    ref, _ = _check("T_slip_5s_1_cells")
    assert abs(np.interp(5.0, out.t, out.A[0]) / M.RICH[0] / ref - 1) < 1e-2


def test_predict_and_measured_time():
    """More cells hold the reductant back longer, and the time is read back from the outlet."""
    rec = _new_record()
    one, five = M.predict(rec, 1), M.predict(rec, 5)
    assert one.slip_time < 0.5 < five.slip_time
    seen, back = M.measured_time(rec.t, five.A + 1e-4, rec.feed_A, (2, 9))
    assert abs(seen - five.slip_time) < 0.05 and abs(back - 1e-4) < 5e-6


def test_wrong_inputs_stop_and_far_inputs_warn():
    """Units and signs are checked, and conditions outside the paper's runs give a warning."""
    for change in ({"u": -1.0}, {"T_in": 20.0}, {"feed_A": 7000.0}):
        with pytest.raises(ValueError):
            _new_record(**change)
    with pytest.raises(ValueError):
        M.predict(_new_record(feed_A=0.007))
    with pytest.raises(ValueError):
        M.predict(_new_record(), limit=2.0)
    with pytest.warns(UserWarning, match="outside the runs"):
        M.predict(_new_record(u=4.0), 1)


def test_stored_claim():
    """A stored claim: the ratio of the paper's groups at 700 K."""
    assert abs(M.PRINTED.R_om / M.gas_diffusivity(700.0) / load_claims(PAGE)["groups_gas"] - 1) < 1e-9
