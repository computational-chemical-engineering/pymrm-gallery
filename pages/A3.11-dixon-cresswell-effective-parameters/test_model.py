"""Fast checks of model.py for page A3.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_printed_relations():
    """Eqs. 23 and 24 at case (1) against the independent check rows."""
    pe_r, pe_a, _ = M.relations(M.CASE1)
    for value, name in ((pe_r, "c1_eq33_PeR_on_R"), (pe_a, "c1_eq31_PeA_on_R")):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol


def test_two_phase_bed():
    """One coarse solve on pymrm: the fluid field at 10 particle diameters to 0.2 %."""
    bed = M.TwoPhaseBed(M.CASE1, m=2).solve()
    for y in (0.0, 0.5, 1.0):
        ref, _ = _check(f"full_c1_T_x2.667_y{y}")
        assert abs(bed.at(8 / 3, y) / ref - 1) < 2e-3


def test_stored_claim():
    """A stored claim: apparent over fluid/wall Biot number far downstream."""
    q = M.deep_parameters(M.CASE1)
    assert abs(q["Bi"] / 3.97 / load_claims(PAGE)["deep_Bi_ratio"] - 1) < 1e-6
