"""Fast checks of model.py for page E2.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys

import pytest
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


def _C():
    pr = load_data("lun-1984-printed-numbers.csv", page=PAGE, dtype=str)
    return M.constants(dict(pr[["name", "printed"]].values))


def test_integrals_and_fits_at_R3():
    """Quadrature of eqs 3.10-3.11 and the fits (3.15)-(3.16) at R = 3 against the second route."""
    C = _C()
    ex = M.collision_integrals(3.0)
    for i, nm in enumerate(("pyy", "pzz", "pxy", "gam")):
        ref, rtol = _check(f"S3_exact_{nm}_R3")
        assert abs(ex[i] / ref - 1.0) <= rtol
    ref, rtol = _check("S3_fit_gam_R3")
    assert abs(M.fit_gam(3.0, C) / ref - 1.0) <= rtol


def test_couette_pymrm_coarse():
    """One pymrm solve of the Couette layer (n = 100): close to solve_bvp, discrete balance at round-off."""
    prob = M.Couette(M.Closures(0.9), 0.5, 10.0)
    r = M.CouetteFV(prob, 100, 0.9).solve().results()
    ref, _ = _check("BVP_th09_nubar")
    assert abs(r["nubar"] - ref) < 1e-6
    assert r["companion"] < 1e-10
    assert r["nit"] <= 20


def test_stored_claim():
    """The stored headline deviation of eq 3.16 against the check table."""
    ref, _ = _check("S3_maxrel_gam")
    assert abs(load_claims(PAGE)["maxrel_gam"] / ref - 1.0) < 1e-6


def test_closures_g0_needs_dg0():
    """A different g0 without its derivative is refused: the derivative of eq 3.3 would stay in the energy flux."""
    with pytest.raises(ValueError):
        M.Closures(0.9, g0=M.g0_one)
    assert M.Closures(0.9, g0=M.g0_one, dg0=M.dg0_one).dg0 is M.dg0_one
