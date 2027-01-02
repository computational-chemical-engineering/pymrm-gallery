"""Fast checks of model.py for page C2.9 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import PlugFlowCheck, PlugFlowCheckEq5, rate, secant_closed_form_eq7  # noqa: E402

PAGE = HERE.name
P3_573 = {"k": 69.3e-6, "KD": 8.7, "KH": 3.2, "KS": 75.0}     # Table 5, eq 3, 573 K
P7_573 = {"k": 8.11e-6, "KD": 7.70}                          # Table 6, eq 7, 573 K


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_check_value_S37_at_T0():
    """S = r_HYD/r_HDS of eqs 3 and 7 at T0 against the second route."""
    v, rtol = _check("T0_table_S37")
    S = rate(7, P7_573, 0.032, 0.19, 0.021) / rate(3, P3_573, 0.032, 0.19, 0.021)
    assert abs(S / v - 1.0) <= rtol


def test_march_closed_form():
    """The pymrm march of eq 7 alone matches the closed form E13 at second order."""
    pf = PlugFlowCheck(P3_573, P7_573, 0.032, 0.19, 0.021, nH=0.0, hds=False)
    exact = secant_closed_form_eq7(0.14, P7_573["KD"], 0.032)
    e1 = abs(pf.march(0.14, 50)["HYD"][0] - exact)
    e2 = abs(pf.march(0.14, 100)["HYD"][0] - exact)
    assert 3.6 < e1 / e2 < 4.4


def test_march_check_value_low_row():
    """Plug flow at Table 3 row 14, case a, Richardson extrapolated, against the second route."""
    v, rtol = _check("R5_573_low_a_S_secant_over_inlet")
    pf = PlugFlowCheck(P3_573, P7_573, 0.0320, 0.196, 0.0013, nH=2.0, fS=0.0)
    lo, hi = pf.march(0.14, 64)["S"][0], pf.march(0.14, 128)["S"][0]
    assert abs((hi + (hi - lo) / 3.0) / v - 1.0) <= rtol


def test_stored_claim_reproduced():
    """The committed S at T0 (eqs 3/7, 573 K) is unchanged."""
    x0 = load_claims(PAGE)["R4_S37_548_over_598"]
    S = [rate(7, p7, *c) / rate(3, p3, *c) for p3, p7, c in (
        ({"k": 15.7e-6, "KD": 11.5, "KH": 1.6, "KS": 86.0}, {"k": 2.78e-6, "KD": 7.39},
         (0.0331, 0.200, 0.0206)),
        ({"k": 215e-6, "KD": 8.2, "KH": 2.9, "KS": 58.0}, {"k": 20.9e-6, "KD": 6.61},
         (0.0311, 0.189, 0.0192)))]
    assert np.isclose(S[0] / S[1], x0, rtol=1e-4)


def test_march_refuses_feed_without_enough_hydrogen():
    """A feed with C_H2 below 5 X C_DBT (case b) raises an error that names the hydrogen."""
    import pytest
    pf = PlugFlowCheck(P3_573, P7_573, 0.129, 0.0756, 0.0682, nH=5.0, fS=1.0)
    with pytest.raises(ValueError, match="hydrogen"):
        pf.march(0.14, 16)


def test_march_stops_when_another_network_uses_up_the_hydrogen():
    """With 4 H2 per hydrogenolysis the check at the start passes and the march itself stops."""
    import pytest

    class FourH2(PlugFlowCheck):
        def _rhs(self, X, Y, sref):
            out = super()._rhs(X, Y, sref)
            r3, r7 = self._rates(X, Y[:, 0] * self.CH0, Y[:, 1] * self.CS0)
            out[:, 0] -= 2 * r3 * self.CD0 / (r3 + r7) / self.CH0
            return out

    with pytest.raises(ValueError, match="runs out in the bed"):
        FourH2(P3_573, P7_573, 0.129, 0.055, 0.0013).march(0.14, 50)
    assert np.isfinite(FourH2(P3_573, P7_573, 0.129, 0.2, 0.0013).march(0.14, 50)["HDS"][0])


def test_eq5_options():
    """``hds=False`` switches eq 5 off, and ``power3`` of eq 3 is refused."""
    import pytest
    p5 = {"k": 205e-6, "KD": 16.4, "KH": 3.20, "KS": 518.0}      # Table 5, eq 5, 573 K
    assert PlugFlowCheckEq5(p5, P7_573, 0.032, 0.19, 0.021, hds=False).r3in[0] == 0.0
    with pytest.raises(TypeError, match="power3"):
        PlugFlowCheckEq5(p5, P7_573, 0.032, 0.19, 0.021, power3=1.0)
