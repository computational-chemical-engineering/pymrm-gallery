"""Fast checks of model.py for page H1.14 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
RUN1 = dict(area=0.055, n_pairs=80, volume=0.3, flow=0.75, t_plus=0.40, phi=0.92, c_start=1203 / M.PPM, c_end=M.C_END, minutes=66.4)
LATE = dict(j=11.7, c_tank=2.2, decay=1.36, area=0.055, n_pairs=80, volume=0.3, flow=0.75, t_plus=0.40, phi=0.92)


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_outlets_against_check_values():
    """One mixed cell, two cells and extrapolated plug flow at the starting water."""
    for name, mixing in (("mixed", 1), ("two_cells", 2), ("plug", M.PLUG)):
        r = M.channel(34.22, 34.22, 80.0, 0.75, M.Config(km=3.4e-5), mixing)
        for key, tag in (("j", "j_A_m2"), ("out", "Cout_mM")):
            ref, rtol = _check(f"start_{name}_3.4e-5_{tag}")
            assert abs(r[key][0] / ref - 1) <= rtol


def test_local_current_meets_the_voltage():
    """The current found for a voltage gives that voltage back."""
    cfg = M.Config(km=5e-5)
    j, share = M.local_current(np.array([10.0]), np.array([100.0]), 0.9, cfg)
    assert abs(M.cell_voltage(j, 10.0, 100.0, cfg)[0] - 0.9) < 1e-9
    assert 0 < share[0] < 1


def test_bounds_hold_for_a_known_coefficient():
    """The bound from a computed batch time stays below the coefficient that made the batch."""
    for mixing in (1, M.PLUG):
        cfg = M.Config(km=4e-5)
        t = M.batches((M.Run(80.0, 0.75, RUN1["c_start"], RUN1["c_start"]),), cfg, mixing)[0].time()
        assert M.floor_from_time(**{**RUN1, "minutes": t})["km"] < cfg.km


def test_stored_claim():
    """The bound from run 1 is the stored claim."""
    assert abs(M.floor_from_time(**RUN1)["km"] / load_claims(PAGE)["c11_floor_run1"] - 1) < 1e-9
    assert abs(M.floor_from_time(**RUN1)["j_shown_start"] / load_claims(PAGE)["c19_shown_start"] - 1) < 1e-9


@pytest.mark.parametrize("wrong", [dict(c_end=40.0), dict(flow=-0.75), dict(phi=1.2), dict(t_plus=0.0), dict(minutes=43.0)])
def test_bound_from_time_refuses(wrong):
    """Inputs on the wrong side raise."""
    with pytest.raises(ValueError):
        M.floor_from_time(**{**RUN1, **wrong})


@pytest.mark.parametrize("wrong", [dict(decay=-1.0), dict(decay=2.6), dict(phi=92), dict(phi=0.3), dict(mixing="both")])
def test_bound_from_current_refuses(wrong):
    """Inputs on the wrong side raise; a value outside the range of the source warns."""
    with pytest.raises(ValueError):
        M.floor_from_current(**{"mixing": "plug", **LATE, **wrong})
    with pytest.warns(UserWarning):
        M.floor_from_time(**{**RUN1, "c_start": 100.0, "minutes": 120.0})
