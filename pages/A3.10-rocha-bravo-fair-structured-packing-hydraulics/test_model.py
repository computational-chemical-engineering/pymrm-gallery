"""Fast checks of model.py for page A3.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
FLEXIPAC2 = (0.018, 0.95)


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_roots_and_fold():
    """Two roots at the test condition, none beyond the fold, against the independent rows."""
    b = M.Bed(FLEXIPAC2, M.WATER[20], 0.007)
    F, P = b.fold()
    for got, name in zip((*b.roots(3.0), F, P), ("test_dP_lower_Pa_m", "test_dP_upper_Pa_m",
                                                 "fold_Fs_F2_0.007", "fold_dP_F2_0.007_Pa_m")):
        ref, rtol = _check(name)
        assert abs(got / ref - 1) <= rtol, name
    assert b.roots(1.02 * F) == []
    assert abs(b.fold_numerical()[1] / P - 1) < 1e-10


def test_newton_pair():
    """One fast solve: pymrm.newton on the pair gives the lower root."""
    b = M.Bed(FLEXIPAC2, M.WATER[20], 0.007)
    assert abs(b.solve_pair(3.0).x[1] * b.PF / b.lower(3.0) - 1) < 1e-9


def test_stored_claim():
    """A stored claim: the lower root at the test condition."""
    b = M.Bed(FLEXIPAC2, M.WATER[20], 0.007)
    assert abs(b.lower(3.0) / load_claims(PAGE)["test_lower"] - 1) < 1e-9
