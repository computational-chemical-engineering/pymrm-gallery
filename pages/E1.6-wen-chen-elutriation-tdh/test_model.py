"""Fast checks of model.py for page E1.6 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def _printed():
    return M.printed_strings(load_data("wen-chen-1982-printed-tables.csv", page=PAGE, dtype=str),
                             load_data("grace-1986-table2.csv", page=PAGE, dtype=str))


def test_correlation_test_condition():
    """E at the test condition (30 um, 0.99 m/s) against the second route."""
    pr = S.printed(_printed(), S.C0)
    ref, rtol = _check("T_E")
    assert abs(M.E_of(30e-6, 0.99, S.state(pr, S.C0)) / ref - 1.0) <= rtol


def test_pymrm_batch_coarse_level():
    """One backward-Euler level in pymrm against the check table, with its mass companion."""
    E, w0 = S.batch_setup(_printed())
    q, run = S.ladder_level(E, w0, 50, S.C0)
    tau, w_e = M.batch_exact(E, w0, S.THETA_END)
    ref, rtol = _check("B_be_err_cut0_N50")
    assert abs((q["w0"] - w_e[0]) / ref - 1.0) <= rtol
    assert run["companion"] < 1e-12


def test_stored_claim():
    """The page's stored exact theta90 ratio against the check table."""
    ref, _ = _check("B_ratio_fines90_eq2_over_exact")
    stored = load_claims(PAGE)
    assert abs(stored["B_ratio_fines90_eq2_over_exact"] - ref) < 1e-6
