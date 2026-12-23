"""Fast checks of model.py for page C2.19 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
C16 = (3.947, 0.3576, 2.0, 0.4)     # near eq. (16) at 275 C


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_closed_form_against_check_row():
    """Conversion at the test condition: 250 C, 1 atm, 0.88 g h/mol, R_g = 2.00."""
    c = tuple(_check(n)[0] for n in ("k_250_R2000", "KA_250_R2000", "KRS_250_R2000")) + (0.0,)
    ref, _ = _check("T_x")
    assert abs(M.conversion(0.88, 1.0, c, _check("Keq_250")[0]) / ref - 1) < 1e-8


def test_reactor_against_closed_form():
    """One fast solve on two grids: extrapolated outlet conversion against the closed form."""
    x = [M.PlugFlow(n, 1.6, 4.0, C16, M.K_BOOK).solve()[0][-1] for n in (80, 160)]
    assert abs((2 * x[1] - x[0]) / M.conversion(1.6, 4.0, C16, M.K_BOOK) - 1) < 1e-3


def test_mixed_feed_against_lsoda():
    """Mixed feed (67.2 A, 18.3 R, 14.5 W) at 3 atm, 250 C, 1.6 g h/mol, against an own LSODA solve."""
    arr = load_data("franckaerts1964-arrhenius.csv", page=PAGE)
    arr = arr[arr["table"].astype(str) == "5"].set_index("constant")
    T = 250 + M.Config().T0
    c = [np.exp(arr.loc[n, "intercept"] + arr.loc[n, "E_cal_mol"] / (2.0 * T)) for n in ("k", "K_A", "K_R", "K_S")]
    line = load_data("franckaerts1964-fig2-line.csv", page=PAGE).to_numpy(float)
    K = M.Data.k_line(type("D", (), {"k2": line})(), 250)
    feed = [1.0, 18.3 / 67.2, 0.0, 14.5 / 67.2]

    def rhs(_, F):
        pA, pR, pS = 3.0 * F[:3] / F.sum()
        r = c[0] * c[1] * (pA - pR * pS / K) / (1 + c[1] * pA + c[2] * pR + c[3] * pS)**2
        return [-r, r, r, 0.0]

    ref = 1 - solve_ivp(rhs, (0, 1.6), feed, method="LSODA", rtol=1e-10, atol=1e-12).y[0, -1]
    x = [M.PlugFlow(n, 1.6, 3.0, c, K, feed=feed).solve()[0][-1] for n in (160, 320)]
    assert abs((2 * x[1] - x[0]) / ref - 1) < 1e-4
    assert abs((2 * x[1] - x[0]) / 0.1137 - 1) < 0.01


def test_stored_claim():
    """A stored claim: E/R_g of k from the printed line and the constant of the lines."""
    arr = load_data("franckaerts1964-arrhenius.csv", page=PAGE)
    E = arr[(arr["table"].astype(str) == "5") & (arr["constant"] == "k")]["E_cal_mol"].iloc[0]
    assert abs(abs(E) / M.Config().R_line / load_claims(PAGE)["r6_k"] - 1) < 1e-9
