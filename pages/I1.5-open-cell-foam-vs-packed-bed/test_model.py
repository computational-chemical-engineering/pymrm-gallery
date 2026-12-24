"""Fast checks of model.py for page I1.5 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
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


def test_plug_flow_and_dispersed_bed():
    """Bed volumes at foam Re 30 against the independent rows."""
    for tag, disp, line in M.VARIANTS:
        ref, rtol = _check(f"V_bed_over_foam_{tag}_30")
        assert abs(M.compare(30.0, line, disp)["volume"] / ref - 1) <= rtol


def test_pymrm_bed_against_closed_form():
    """One fast solve pair: the extrapolated outlet of a dispersed bed."""
    N, Pe = 6.0, 14.0
    assert abs(M.slip_richardson(N, Pe, 100) - M.slip_closed(N, Pe)) < 3e-5


def test_stored_claim():
    """A stored claim: Table 2's volume ratio at foam Re 10."""
    assert abs(M.compare(10.0, "T2")["volume"] / load_claims(PAGE)["V_T2_10"] - 1) < 1e-9
