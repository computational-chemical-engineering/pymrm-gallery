"""Fast checks of model.py for page J3.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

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
