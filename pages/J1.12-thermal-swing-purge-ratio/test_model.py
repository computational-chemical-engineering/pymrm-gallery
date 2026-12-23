"""Fast checks of model.py for page J1.12 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_equilibrium_limit():
    """The closed form against the independent check rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    for lam, xi in ((0.8, 9), (0.8, 15), (0.2, 8)):
        row = cv.loc[f"Req_lam{lam}_xi{xi}"]
        assert abs(M.purge_equilibrium(xi, 7.5, lam) / row.value - 1) <= row.rtol


def test_similarity_in_pymrm():
    """One fast solve per temperature: R(gamma) = B R(1), and the cycle balance closes."""
    cold = M.PeriodicCycle(20, 20, 15.0, 7.5, 0.8, 1.0).solve()
    hot = M.PeriodicCycle(20, 20, 15.0, 7.5, 0.8, 0.5).solve()
    assert abs(hot["R"] / (M.affinity_ratio(0.8, 0.5) * cold["R"]) - 1) < 1e-8
    assert abs(hot["balance"]) < 1e-9


def test_stored_claim():
    """A stored claim: the best bed length in the equilibrium limit."""
    assert abs(M.optimum_equilibrium(7.5, 0.8)["xi"] / load_claims(PAGE)["xi_eq_0.8"] - 1) < 1e-9
