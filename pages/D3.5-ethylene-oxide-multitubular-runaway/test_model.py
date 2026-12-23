"""Fast checks of model.py for page D3.5 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import (CooledTube, Kinetics, KineticsI_II, inlet, run_rates_vs_model,  # noqa: E402
                   table6_model3)
from pymrm.checks import find_roots  # noqa: E402

PAGE = HERE.name
C211 = "C2.11-borman-westerterp-eo-selectivity"
CP = 0.25 * 4184.0                       # J/(kg K), C2.10's c_p (page choice)


def _kin(F=None):
    par = table6_model3(load_data("borman-1995-table6.csv", page=C211, dtype=str))
    F = load_claims(C211)["F_fig6"] if F is None else F
    return Kinetics(par, F=F, P_total=5.0)


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_check_value_inlet_heat():
    """Inlet heat release at B with F_fig6 against the second route."""
    v, rtol = _check("q_in_B_F6")
    assert abs(_kin().heat(500.0, inlet(0.018)) / v - 1.0) <= rtol


def test_models_I_II_selectivity():
    """Models I and II with the 476 K constants against C2.11's claims at the Figure 6 point."""
    T6 = load_data("borman-1995-table6.csv", page=C211, dtype=str)
    P = np.array([0.09, 1.06, 0.07, 0.06, 0.07])           # bar, caption of Figure 6
    n = np.append(P, 5.0 - P.sum())                        # amounts in proportion to P
    for m in ("I", "II"):
        par = table6_model3(T6, m)
        for p in par.values():
            p["pair"] = {}
        s = 100.0 * KineticsI_II(par, P_total=5.0).selectivity(476.0, n)
        assert abs(s / load_claims(C211)[f"sigma_T_model{m}_pct"] - 1.0) < 1e-9


def test_element_balances_on_a_tube():
    """C, H and O are kept cell by cell by the first-order upwind tube."""
    tb = CooledTube(_kin(), 0.018, 500.0, 19.56, CP, 600.0, 200)
    tb.trace("h", np.geomspace(80.0, 19.56, 4))
    f = tb.faces
    for inv in (2 * f[:, 0] + f[:, 2] + 2 * f[:, 3], 4 * f[:, 0] + 4 * f[:, 3] + 2 * f[:, 4],
                2 * f[:, 1] + 2 * f[:, 2] + f[:, 3] + f[:, 4]):
        assert np.max(np.abs(inv - inv[0])) / abs(inv[0]) < 1e-12


def test_frozen_limit_root():
    """A long frozen-composition tube ends at the lower root of q(T) = h (T - T_c)."""
    k, h, Tc = _kin(), 19.56, 476.0
    g = lambda T: k.heat(T, inlet(0.018)) - h * (T - Tc)
    root = find_roots(g, Tc, 527.0, n_scan=64, xtol=1e-12)["roots"]
    assert len(root) == 1
    tb = CooledTube(k, 0.018, Tc, h, CP, 60.0 * CP / h, 100, mode="frozen").solve()
    assert abs(tb.outlet()[6] / root[0] - 1.0) < 1e-12


def test_stored_claim():
    """The committed critical cooling at M is the check row's within its rtol."""
    v, rtol = _check("hcrit_MV_M_F6")
    assert abs(load_claims(PAGE)["hcrit_MV_M_F6"] / v - 1.0) <= rtol


def test_run_rates_reproduce_c211_factors():
    """The run rates in units of model III give C2.11's factors F_row1 to F_row3 and, with them,
    the measured rates at the outlet composition."""
    par = table6_model3(load_data("borman-1995-table6.csv", page=C211, dtype=str))
    t4 = load_data("borman-1995-table4.csv", page=C211, dtype=str)
    cl = load_claims(C211)
    for i, r in t4.iterrows():
        R1, R2 = (float(r[f"r{j}_1e-6_mol_per_kg_s"]) * 1e-6 for j in (1, 2))
        a, c = run_rates_vs_model(par, R1, R2, float(r.W_g) * 1e-3, float(r.flow_g_per_s) * 1e-3,
                                  0.018, float(r.T_K), float(r.P_MPa) * 10.0)
        assert abs(c / a / cl[f"F_row{i + 1}"] - 1.0) < 1e-6
        assert 0.0 < a < 1.0 < c
