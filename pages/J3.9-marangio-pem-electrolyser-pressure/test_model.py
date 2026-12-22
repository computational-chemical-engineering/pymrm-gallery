"""Fast checks of model.py for page J3.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_refit_against_check_row():
    """The refit of test B without a cathode loss gives the misfit of the independent check table."""
    data = {"points": load_data("marangio-2009-fig19.csv", page=PAGE)}
    x, y, _ = M.measured(M.C0, data, "B")
    rms = 1e3 * M.refit(M.C0, x, y, M.TK["B"], cathode=None)["rms"]
    assert abs(rms / load_claims(PAGE)["rms_noc_B_mV"] - 1) < 1e-4


def test_membrane_uniform_when_water_leaves():
    """Drag larger than back flow: w = 1 for every pair of laws."""
    for pair in M.PAIRS:
        assert abs(M.Membrane(M.C0, 25, pair).solve(*M.C0.flat_pe) - 1).max() < 1e-9


def test_starved_membrane_against_closed_form():
    """One fast solve with back flow larger than drag, against the closed form."""
    pair = (0, 0)
    pe = M.STARVED[pair]
    m = M.Membrane(M.C0, 50, pair)
    fv = m.resistance(m.solve(*pe), 313.15)
    assert abs(fv / M.resistance(M.C0, *pe, pair, 313.15) - 1) < 2e-4


def test_stored_claim():
    """A stored claim: the Nernst term from 1 to 7 MPa at 40 C."""
    assert abs(1e3 * M.nernst(M.C0, 313.15, 7.0) / load_claims(PAGE)["nernst_40_mV"] - 1) < 1e-6
