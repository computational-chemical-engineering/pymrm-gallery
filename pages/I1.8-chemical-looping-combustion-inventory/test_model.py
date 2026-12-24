"""Fast checks of model.py for page I1.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_table12_and_closure():
    """Table 12 row 2 against Eq. 66 and the closure optimum at the test condition."""
    P, dX = M.eq66_phi(2, 0.0, 0.2)
    ref, rtol = _check("t12_r2_X0.0_k0.2_Phi")
    assert abs(P / ref - 1.0) <= rtol and abs(M.closure_phi(2, 0.0, dX) / P - 1.0) < 1e-12
    x, m = M.closure_opt(0.4, 1.0)
    ref, rtol = _check("closure_rho1_dX0.4_mtot_tau_units")
    assert abs(x - 0.7) < 1e-9 and abs(m / ref - 1.0) <= rtol


def test_pymrm_loop():
    """pymrm loop: exact on the symmetric loop, first order on an asymmetric one, conservative."""
    s = M.LoopPBE(50, 0.25, 0.25).solve()
    assert abs(s["dX"] / 0.2 - 1.0) < 1e-12 and abs(s["norm_A"]) < 1e-12
    e = M.loop_exact(0.5, 0.2)
    ref, rtol = _check("loop1_mu0.5_0.2_dX")
    assert abs(e["dX"] / ref - 1.0) <= rtol
    s = M.LoopPBE(400, 0.5, 0.2).solve()
    assert abs(s["dX"] / e["dX"] - 1.0) < 1e-2 and abs(s["norm_A"]) < 1e-12


def test_transfer_operator_and_stored_claim():
    """Transfer operator on the symmetric shrinking-core loop at the test condition, and a stored claim."""
    t = M.transfer_loop(2, 400, 0.27828191, 0.27828191)
    ref, rtol = _check("loop2_sym_kappaat_dX0.4_ratio_MC")
    assert abs(t["ratio"] / ref - 1.0) <= rtol
    ref, _ = _check("loop1_sym_dX0.4_inventory_ratio")
    assert abs(load_claims(PAGE)["c14_ratio_0p4"] / ref - 1.0) < 1e-9


def test_loop_quadrature():
    """Quadrature loop: equals the exact constant-rate loop; closure ratio of row 1 follows the loop's own row."""
    one = lambda x, y: 1.0
    q = M.loop_quadrature(one, one, 0.5, 0.2)
    assert abs(q["dX"] / M.loop_exact(0.5, 0.2)["dX"] - 1.0) < 1e-9
    with pytest.raises(ValueError, match="infinite time"):
        M.loop_quadrature(lambda x, y: x, lambda x, y: y, 0.1, 0.1)
    t = M.transfer_loop(1, 200, 0.3, 0.3)
    inv = M.inventory_ratios(0.3, 0.3, t["xinF"], t["xinF"] - t["dX"], t["dX"], law=1)
    assert abs(t["ratio"] / inv["ratio_FR"] - 1.0) < 1e-12
