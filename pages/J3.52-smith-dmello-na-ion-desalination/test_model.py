"""Fast checks of model.py for page J3.52 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _data(name):
    return load_data(f"smith-dmello-2016-{name}.csv", page=PAGE)


def test_closed_form_rows():
    """Every closed-form row of the check table within its tolerance."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    rows = M.closed_form_rows(M.removal_points(_data("fig5"), _data("fig7"), _data("fig8")))
    assert len(rows) > 20
    for name, value in rows.items():
        assert abs(value / cv.value[name] - 1) <= cv.rtol[name], name


def test_coarse_cycle_balances():
    """One fast cycle: the split adds up to the voltage and the salt balance closes."""
    r = M.DesalinationCell(M.NMO, M.ocp(_data("fig2-ocp-nmo")), nx=3, ny=4).cycle()
    assert r["closing"] < 1e-8
    assert r["salt_gap"] < 1e-10
    assert 0.5 < r["removal"] < 0.68


def test_stored_claim():
    """A stored claim: the cost of one front over the thermodynamic minimum."""
    assert abs(M.front_ratio(0.0) / load_claims(PAGE)["front_flat"] - 1) < 1e-9
