"""Fast checks of model.py for page J1.26 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_shortcut_shock_and_composite():
    """The shortcut at a shock node and at a composite-front node against the check rows."""
    for key, a, b in (("Mn", 326, 387), ("Fe", 301, 400)):
        s = M.shortcut(M.MATERIALS[key], M.Process(), float(a), float(b))
        for q in ("th", "tc", "ta", "Phi", "r", "Pr", "e"):
            ref, rtol = _check(f"sc_{key}_{a}_{b}_{q}")
            assert abs(s[q] / ref - 1) <= rtol


def test_column_uptake_and_co2_balance():
    """One fast solve on 30 cells: f near the check value, CO2 balance closed."""
    d = M.adsorption(M.FE, M.Process(), 305.0, 351.0, N=30, n_t=120)
    assert abs(d["f"] / _check("uptake_f_Fe")[0] - 1) < 6e-3
    assert abs(sum(d["budget"]) - d["f"]) < 1e-8


def test_closed_cooling_keeps_the_gas():
    """A closed cooling step conserves CO2 and lowers the pressure."""
    pr = M.Process()
    col = M.Column(M.MN, pr, 10)
    u = col.state(0.9, 387.0)
    v, c = col.cooling(u, pr.P, 300.0, 20)
    co2 = [pr.eps * q[:, 0] * pr.y_F * P * M.BAR / (M.R * 100 * q[:, 1]) + pr.rho * q[:, 2] for q, P in ((u, pr.P), (v, c["P"]))]
    assert abs(co2[1].sum() / co2[0].sum() - 1) < 1e-8
    assert c["P"] < pr.P


def test_stored_claim():
    """A stored claim: the shortcut's recovery of MOF-Mn."""
    s = M.shortcut(M.MN, M.Process(), 326.0, 387.0)
    assert abs(s["r"] / load_claims(PAGE)["sc_Mn_r"] - 1) < 1e-8
