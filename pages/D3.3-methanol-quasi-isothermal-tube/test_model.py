"""Fast checks of model.py and closed_form.py for page D3.3 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as D  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C24 = _load(HERE.parent / "C2.4-graaf-methanol-synthesis" / "model.py", "c24_model")
KIN = C24.GraafKinetics()
Y_FEED = np.array([0.0410, 0.0300, 0.8110, 0.0060, 0.0010])   # vandenbussche-1996-table1.csv, C2.4 species order
Y_I = 0.1110
DH = D.heats(C24.EQUIL_VBF, C24.R_GAS)
A_D = 4 * 200.0 / (0.040 * 1200.0)


def _rel(a, name):
    return abs(a / CHECK.loc[name, "value"] - 1.0)


def test_heats_match_check_values_and_add_up():
    assert _rel(DH[0], "R1_dH_A_J_per_mol") < 1e-11
    assert _rel(DH[1], "R1_dH_B_J_per_mol") < 1e-11
    assert abs(DH[2] - DH[0] - DH[1]) < 1e-9


def test_equilibrium_two_routes_and_inert():
    kp1, kp2, _ = C24.equilibrium_constants(513.2)
    x1 = C24.equilibrium_composition(Y_FEED, 513.2, 98.0, KIN)[1]
    x2 = cf.extents_nested(Y_FEED, 513.2, 98.0, kp1, kp2)
    assert np.max(np.abs(x1 - x2)) < 1e-12
    y = cf.y_from_extents(Y_FEED, Y_I, C24.NU, x1)
    assert abs(y.sum() - 1.0) < 1e-14
    assert _rel(y[3], "TC_yeq_CH3OH") < 1e-10


def test_cooled_tube_test_condition_and_sensitivity():
    tubes = []
    for n in (500, 1000):
        tb = D.CooledTube(KIN, C24.NU, Y_FEED, Y_I, 98.0, DH, 30.0, A_D, CHECK.loc["TC_tau_T1_Ar", "value"], n, 460.0)
        tb.solve_at(460.0)
        tb.solve_at(513.2)
        tubes.append(tb)
    y = D.richardson(*(t.y_out() for t in tubes))
    assert _rel(y, "TC_cooled_tube_yCH3OH_out") < 1e-8
    d = D.richardson(*(t.sensitivity("T_c")[0] for t in tubes))
    assert _rel(d, "TC_cooled_tube_dy_dTc_out") < 1e-6
    inv = tubes[1].invariants()
    for k in ("C", "H", "O"):
        assert np.ptp(inv[k]) < 1e-14


def test_co2_route_rates_equal_page_c25_and_accept_complex_T():
    c25_dir = HERE.parent / "C2.5-vandenbussche-froment-methanol-co2-route"
    c25 = _load(c25_dir / "model.py", "c25_model")
    par = c25.table2(pd.read_csv(c25_dir / "data" / "vandenbussche-1996-table2.csv", comment="#", dtype=str))
    kin = D.CO2RouteKinetics(par, C24.equilibrium_constants, c25.R_GAS)
    f, T = 98.0 * np.array([0.03, 0.028, 0.78, 0.02, 0.004]), 500.0
    assert np.allclose(kin.rates(f, T), c25.Kinetics(par).rates(f, T), rtol=1e-12)
    step = kin.rates(f, T + 1e-30j).imag / 1e-30
    central = (kin.rates(f, T + 1e-3) - kin.rates(f, T - 1e-3)) / 2e-3
    assert np.allclose(step, central, rtol=1e-6)


def test_stored_claim_is_loadable():
    from gallery_utils import load_claims
    stored = load_claims("D3.3-methanol-quasi-isothermal-tube")
    assert stored["r4_verdict_design"] == "BEATS" and np.isfinite(stored["r4_Delta_design"])
    assert abs(stored["r1_dH_A"] / CHECK.loc["R1_dH_A_J_per_mol", "value"] - 1.0) < 1e-9
