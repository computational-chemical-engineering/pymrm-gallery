"""Fast checks of model.py for page J6.1 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
F9 = M.Fig9(load_data("cassano2000-fig9.csv", page=PAGE), M.Config())
SHARE, T0 = F9.share("P25", 9), F9.thickness(9, 0.1)  # P25 at marker 9, 0.1 g/L, DIGITISED


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_modes_against_integral_equation():
    """Absorbed fraction at 0.1 g/L, both inlets, against the check rows."""
    for inlet in M.INLETS:
        ref, rtol = _check(f"T_A_{inlet}_C0.1")
        assert abs(M.slab(T0, SHARE, inlet).A / ref - 1) <= rtol


def test_finite_volumes_first_order_and_balance():
    """One small pymrm ladder: first order towards the modes, photons conserved."""
    r = M.ladder(T0, 1 - SHARE, (100, 200, 400), n_dir=4, inlet="diff")
    assert 0.9 < r["order"]["A"] < 1.05
    assert abs(r["A"] / M.slab(T0, SHARE, "diff", n_dir=4).A - 1) < 1e-4
    assert r["balance"] < 1e-12


def test_no_scattering_is_the_zero_reflectance_model():
    """Without scattering the modes return 1 - exp(-t0)."""
    assert abs(M.slab(2.0, 1.0, "col").A - -np.expm1(-2.0)) < 1e-12


def test_omega_as_a_function_of_depth():
    """A constant function gives the number's answer; a step agrees with the adding of two layers."""
    a = {k: M.SlabRTE(4.0, w, 100, n_dir=4, inlet="col").solve()["A"]
         for k, w in (("0.9", 0.9), ("f", lambda t: 0.9 + 0 * t), ("0.7", 0.7), ("step", lambda t: np.where(t < 2, 0.9, 0.7)))}
    assert a["f"] == a["0.9"] and abs(a["step"] / 0.5409 - 1) < 5e-3  # 0.5409: adding of two layers


def test_stored_claim():
    """A stored claim: the plateau of P25 at marker 9 for diffuse light."""
    assert abs(M.plateau(SHARE) / load_claims(PAGE)["p25_m9_diff"] - 1) < 1e-6
