"""Fast checks of model.py for page C2.14 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_beds_against_check_rows():
    """Eqs. 37 and 38 and the closed beds at 30 min against the independent check rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    for mode, name in (("eq37", "eq37"), ("eq38", "eq38"), ("one", "one"), ("counter", "counter"), ("split", "par")):
        d = M.bed(M.Kinetics(), mode, 30.0)
        for key in ("E", "tau", "cex"):
            value, rtol = cv.loc[f"bed_{name}_tc30_{key}", ["value", "rtol"]]
            assert abs(d[key] / value - 1) <= rtol


def test_population_balance():
    """One fast solve: 100 cells give the ethene selectivity to 1e-3 and close the coke balance."""
    d = M.staged_bed(M.Kinetics(), "counter", 30.0, 100)
    ref = M.closed_bed(M.Kinetics(), "counter", 30.0)
    assert abs(d["E"] / ref["E"] - 1) < 1e-3
    assert abs(d["balance"] - 1) < 1e-10


def test_staged_bed_refuses_parts():
    """``staged_bed`` knows one or two equal stages and says so."""
    with pytest.raises(TypeError):
        M.staged_bed(M.Kinetics(), "counter", 30.0, 100, parts=(1 / 3,) * 3)


def test_unequal_stages_start_themselves():
    """``StagedBed.solve`` without a start solves three stages and closes the coke balance."""
    d = M.StagedBed(M.Kinetics(), 30.0, parts=(1 / 3,) * 3, n_coke=100).solve()
    assert abs(d["balance"] - 1) < 1e-8


def test_stored_claim():
    """A stored claim: coke leaving over coke made with Eq. 38 at 30 min."""
    assert abs(M.paper_bed(M.Kinetics(), "eq38", 30.0)["balance"] / load_claims(PAGE)["c4_ratio_30"] - 1) < 1e-6
