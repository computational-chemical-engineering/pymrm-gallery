"""Fast checks of model.py for page B2.4 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_check_rows():
    """Every row of the independent check table within its tolerance."""
    cv = load_data("check_values.csv", page=PAGE)
    got = M.check_rows(load_data("beeckman1979-table1.csv", page=PAGE), load_data("beeckman1979-table2.csv", page=PAGE))
    for r in cv.itertuples():
        assert abs(got[r.name] - r.value) <= r.rtol * abs(r.value), r.name


def test_pore_against_scipy():
    """One fast solve: the pore of 1982 with 4 cells per slice against the shooting route."""
    p = M.Pore82()
    a = M.Chain(*M.slice_table(p, "B", 4)).start()[1]
    b = M.Chain(*M.scipy_table(p, ("B",))["B"]).start()[1]
    assert abs(a / b - 1) < 1e-3


def test_stored_claim():
    """A stored claim: the half gap of the printed pores with coke of 75 angstrom."""
    q = M.printed_set(load_data("beeckman1979-table2.csv", page=PAGE), 75)
    assert abs(q.half_gap() / load_claims(PAGE)["half_gap_75"] - 1) < 1e-6
