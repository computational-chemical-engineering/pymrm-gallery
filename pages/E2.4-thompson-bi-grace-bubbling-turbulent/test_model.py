"""Fast checks of model.py for page E2.4 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402
import studies as S  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _pr():
    return S.printed(load_data("thompson-bi-grace-1999-printed-tables.csv", page=PAGE, dtype=str))


def test_closed_forms_test_condition():
    """Danckwerts closed form and the eigenmode route at the test condition against the second route."""
    p = _pr()["p"]
    ref, rtol = _check("TC_ADPFR_X_closed")
    assert abs(M.x_adpfr(p, 2.41, 0.5, 0.5) / ref - 1.0) <= rtol
    ref, rtol = _check("TC_G2PB_X")
    assert abs(M.two_phase_exact(M.phases(p, 2.41, 0.5, 0.5, 0.0))["X"] / ref - 1.0) <= rtol


def test_pymrm_coarse_level():
    """One pymrm solve (G2PB, downward H-phase gas flow): discrete balance and closeness to the exact route."""
    p = _pr()["p"]
    ph = M.phases(p, 2.41, 0.5, 0.5, 0.0)
    sol = M.TwoPhaseFV(ph, 250).solve()
    ref, _ = _check("TC_G2PB_X")
    assert ph["uH"] < 0.0
    assert sol.companion() < 1e-10
    assert abs(sol.X - ref) < 1e-3


def test_stored_claim():
    """The stored C1 corner minimum, with U on its half unit as well, against the check table's minimum at the printed U
    (lower by the U corners) and against an independent scan of all corners by a second reviewer (0.810, three digits)."""
    ref, _ = _check("A_C1_mean_excess_pts_min_over_corners_and_eps")
    stored = load_claims(PAGE)["c1_min_mean_bed"]
    assert stored < ref
    assert abs(stored - 0.810) < 5e-4
