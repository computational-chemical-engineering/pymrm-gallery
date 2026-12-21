"""Fast checks of model.py for page H1.2 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_chain_against_check_table():
    """Route A at the test condition and the closed-form crossing against the check table."""
    st = M.solve_chain(M.Case(573.0), 1e-4, 1.0)
    for name, val in (("test_J", st["J"]), ("test_theta2", st["theta2"]), ("Tstar_1um_Ed10", M.t_star(1e-4))):
        ref, rtol = _check(name)
        assert abs(val / ref - 1.0) <= rtol


def test_pymrm_route_coarse():
    """One pymrm solve at n = 16 (573 K, 1 um): no restart, conservative faces, equal to route A."""
    ref, _ = _check("test_J")
    sol = M.MembraneFV(M.Case(573.0), 1e-4, 16).solve()
    assert sol["restarts"] == 0 and sol["spread"] < 1e-10
    assert abs(sol["J"] / ref - 1.0) < 1e-10


def test_stored_claim():
    """The stored crossing temperature against the check table."""
    ref, _ = _check("Tstar_1um_Ed10")
    assert abs(load_claims(PAGE)["tstar_1um"] / ref - 1.0) < 1e-9
