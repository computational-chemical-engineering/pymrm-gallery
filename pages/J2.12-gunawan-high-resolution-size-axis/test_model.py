"""Fast checks of model.py for page J2.12 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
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


def test_steady_ratio_and_limit():
    """Extra crystals with the face open: linear solve against the closed form of the check table."""
    ref, rtol = _check("lw_steady_number_ratio_h0.01")
    assert abs(M.unlimited_steady(M.Crystallizer(), 0.00168, 0.01)[0] / ref - 1) <= rtol
    assert abs(M.unlimited_steady(M.Crystallizer(), 0.5, 1e-3)[0] / M.excess_factor(0.5) - 1) < 2e-3


def test_pymrm_balance():
    """One fast solve against the scipy route, and the number balance."""
    r = M.SizeBalance().solve()
    ref, rtol = _check("steady_exact_inflow_vanleer")
    assert abs(r["area"] / (0.01 * 2000) / ref - 1) <= rtol
    assert abs(r["number"] - 1) < 1e-8


def test_box_seed():
    """The printed scheme on the box seed."""
    for s in ("hr", "lw"):
        ref, rtol = _check(f"box_{s}_L1_n200")
        assert abs(M.box_seed(200, s, 0.5)["L1"] / ref - 1) <= rtol


def test_number_balance_sees_the_open_face():
    """Empty start: the closed face passes, the open one does not, and misuse raises."""
    cr = M.Crystallizer(G0=0.05, B0=2.0, tau=300.0, gamma=0.02, z=0.4)
    f0 = np.zeros(400)
    ratio = {face: M.number_balance(M.march(cr, f0, 0.5, 0.5, 300.0, "lw", face), f0, 0.5, 300.0, cr.B0, cr.tau)
             for face in ("zero points", "closed")}
    assert ratio["zero points"] > 1.5 and abs(ratio["closed"] - 1) < 1e-3
    with pytest.raises(ValueError, match="end of the size axis"):
        M.number_balance(np.ones(5), np.ones(5), 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="Courant"):
        M.march(cr, f0, 0.5, 50.0, 300.0)
    with pytest.raises(ValueError, match="too short"):
        M.SizeBalance(cr, h=0.5, L_max=20.0)


def test_number_balance_with_the_time_step():
    """A coarse time step moves the balance of a closed run; with ``k`` given it is 1 to round-off."""
    cr = M.Crystallizer(G0=0.01, B0=1.0, tau=100.0, gamma=1.0, z=0.0)
    f0 = np.zeros(2000)
    f = M.march(cr, f0, 0.2, 10.0, 100.0, "lw", "closed")
    assert abs(M.number_balance(f, f0, 0.2, 100.0, 1.0, 100.0) - 1.030) < 1e-3
    assert abs(M.number_balance(f, f0, 0.2, 100.0, 1.0, 100.0, k=10.0) - 1) < 1e-12


def test_number_balance_raises_when_the_seed_has_left():
    """A seed grown past the end of the axis, with nucleation behind it."""
    cr = M.Crystallizer(G0=0.02, B0=1.0, tau=np.inf, gamma=0.05, z=0.0)
    x = (np.arange(300) + 0.5) * 0.1
    f0 = 300 * np.exp(-(x - 24) ** 2 / 0.5)
    f = M.march(cr, f0, 0.1, 1.0, 600.0)
    with pytest.raises(ValueError, match="expected crystals"):
        M.number_balance(f, f0, 0.1, 600.0, 1.0)


def test_changing_nucleation_rate_and_zero_growth():
    """A rate that is a function of time closes the balance, a constant function changes nothing, and G(0) = 0 raises."""
    cr = M.Crystallizer(G0=0.05, B0=2.0, tau=300.0, gamma=0.02, z=0.4)
    f0 = np.zeros(400)

    def rate(s):
        return 2.0 * (1 + 0.9 * np.sin(2 * np.pi * s / 50))

    f = M.march(cr, f0, 0.5, 0.5, 300.0, nucleation=rate)
    assert abs(M.number_balance(f, f0, 0.5, 300.0, rate, 300.0, k=0.5) - 1) < 1e-10
    assert abs(M.number_balance(f, f0, 0.5, 300.0, rate, 300.0) - 1) < 2e-3
    assert np.array_equal(M.march(cr, f0, 0.5, 0.5, 300.0), M.march(cr, f0, 0.5, 0.5, 300.0, nucleation=lambda s: 2.0))
    with pytest.raises(ValueError, match="G0 > 0"):
        M.Crystallizer(G0=0.0)
    for h, k in ((-0.5, 0.5), (0.5, 0.0)):
        with pytest.raises(ValueError, match="h > 0"):
            M.march(cr, f0, h, k, 300.0)


def test_stored_claim():
    """A stored claim: the steady ratio at h = 0.01 um."""
    assert abs(M.unlimited_steady(M.Crystallizer(), 0.00168, 0.01)[0] / load_claims(PAGE)["c3_ratio_h001"] - 1) < 1e-6
