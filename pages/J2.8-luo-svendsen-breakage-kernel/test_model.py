"""Fast checks of model.py for page J2.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_total_rate_and_fractions():
    """Eqs. 28 and 29 at 3 mm, 0.5 m2/s3 against the independent check rows."""
    k = M.Kernel()
    for r, tag in ((0.0, "r0"), (11.4, "r11"), (31.4, "r31")):
        ref, rtol = _check(f"T_rate_{tag}")
        assert abs(k.total(3e-3, 0.5, r) / ref - 1) <= rtol
        ref, rtol = _check(f"T_first_bin_{tag}")
        assert abs(k.fractions(3e-3, 0.5, r)[0] / ref - 1) <= rtol


def test_balance_against_adjoint():
    """One fast solve: 81 pivots give the adjoint d32 to 0.5 % and close the mass balance."""
    q = M.BreakageBalance(M.Kernel(), 81, 11.4).solve(1.0)
    ref, _ = _check("pbe_tau1_d32_mm_r11")
    assert abs(q["d32"] * 1e3 / ref - 1) < 5e-3
    assert abs(q["mass"] - 1) < 1e-5


def test_changed_oil_tension_needs_the_system():
    """A changed sigma_ow is not ignored silently; both named systems keep their own tension."""
    cfg = M.Config(sigma_ow=0.03, rho=1100.0, nu=2e-6)
    with pytest.raises(ValueError, match="sigma_ow"):
        M.Kernel(cfg)
    assert M.Kernel(cfg, "aw").sigma == cfg.sigma_aw
    same = M.Kernel(M.Config(sigma_aw=0.03, rho=1100.0, nu=2e-6))
    assert M.Kernel(cfg, "ow").total(1e-3, 1.0) == same.total(1e-3, 1.0)


def test_stored_claim():
    """A stored claim: the large-bubble limit of the first interval."""
    assert abs(M.Kernel().limit_shape()["first"] / load_claims(PAGE)["c16_first"] - 1) < 1e-9
