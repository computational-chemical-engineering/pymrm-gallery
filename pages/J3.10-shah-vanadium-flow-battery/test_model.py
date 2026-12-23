"""Fast checks of model.py for page J3.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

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


def test_closed_forms():
    """Rows without a grid: discharge time, conductivities, voltages at rest."""
    rows = M.closed_form_rows()
    for name in ("t_dis_closed_base_s", "t_dis_closed_w2_s", "kappa_eff_neg_start_dh14", "rest_voltage_ln_V"):
        ref, rtol = _check(name)
        assert abs(rows[name] / ref - 1) <= rtol


def test_impossible_charge():
    """The closed form refuses a charge that needs more V(III) than the outlet can supply."""
    p = M.Case()
    limit = M.charge_limit(p) * p.t_charge / M.soc_faraday(p)
    assert M.discharge_time(replace(p, t_charge=0.999 * limit)) > 0
    for q in (replace(p, t_charge=1.001 * limit), replace(p, V_T=100e-6), replace(p, current=20.0)):
        with pytest.raises(ValueError, match="V\\(III\\)"):
            M.discharge_time(q)


def test_short_charge():
    """The closed form refuses a charge that is too short for a quasi-steady balance."""
    assert M.discharge_time(replace(M.Case(), t_charge=300.0)) > 0
    for q in (replace(M.Case(), t_charge=100.0), replace(M.Case(), flow=0.3e-6, t_charge=500.0)):
        with pytest.raises(ValueError, match="too short for a quasi-steady balance"):
            M.discharge_time(q)


def test_start_against_solve_bvp():
    """One fast solve: the cell at t = 0+ on 48 cells against solve_bvp."""
    cell = M.FlowCell(nx=48, ny=2, growth=1 + 2.88 / 48)
    ref, _ = _check("E_start_dh14_V")
    assert abs(cell.voltage(cell.at_start()) - ref) < 2e-4
    assert abs(M.cell_bvp(M.Case())["E"] - ref) < 1e-7


def test_vanadium_balance():
    """300 s of charge close Eq. 34, and the literal pump reading does not."""
    run = M.FlowCell(nx=8, ny=4).cycle(stop=300.0)
    assert run["closure"] < 1e-8 and run["retries"] == 0
    p = replace(M.Case(), velocity_factor=1 / 0.68)
    assert M.FlowCell(p, nx=8, ny=4).cycle(stop=300.0)["closure"] > 1e-3


def test_stored_claim():
    """A stored claim: the smallest k of the maps."""
    points = load_data("shah2008-electrode-maps.csv", page=PAGE, dtype={"map": str})
    k = M.study_map_k(None, {"points": points})["c10_k_min"]
    assert abs(k / load_claims(PAGE)["c10_k_min"] - 1) < 1e-9
