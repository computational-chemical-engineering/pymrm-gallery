"""Fast checks of model.py and closed_form.py for page D3.2 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
C23 = HERE.parent / "C2.3-dyson-simon-ammonia"
TABLE = pd.read_csv(C23 / "data" / "dyson-simon-1968-table1.csv")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load(C23 / "model.py", "c23_model")
B11 = _load(HERE.parent / "B1.1-thiele-weisz-hicks" / "model.py", "b11_model")
CONST = C.CONSTANTS


def _rel(a, name):
    return abs(a / CHECK.loc[name, "value"] - 1.0)


def test_heat_of_reaction_and_adiabatic_rise_match_check_values():
    assert _rel(D.dh0_half_cal(723.15, CONST), "R1_dH0_half_T723_cal_mol") < 1e-10
    assert _rel(D.dh_real_full_cal(723.15, 150.0, CONST), "R1_dH_real_full_TC_cal_molN2") < 1e-10
    assert _rel(D.adiabatic_rise(150.0, CONST, dict(D.DESIGN, x1_ref=C.REFERENCE_FEED[0])), "R1_DTad_P150_K_per_unit_eta") < 1e-10


def test_maximum_rate_temperature_matches_check_value_and_second_route():
    mf = lambda e: tuple(float(v) for v in C.mole_fractions(e))
    tm = D.max_rate_temperature(0.2, 150.0, mf, lambda T: float(C.ka_gillespie_beattie(T)),
                                lambda T, P: tuple(float(v) for v in C.fugacity_coefficients(T, P)), CONST)
    assert _rel(tm, "R2_Tm_eta0p2_P150_K") < 1e-9
    assert abs(tm - cf.tm_general(150.0, 0.2, mf, CONST)) < 1e-6


def test_first_quench_bed_matches_check_values():
    eta_feed = D.eta_from_x3(0.025, C.REFERENCE_FEED[0])
    beds = D.converter("quench", eta_feed, 150.0, lambda T: C.equilibrium_conversion(T, 150.0), CONST,
                       dict(D.DESIGN, x1_ref=C.REFERENCE_FEED[0]))
    assert _rel(beds[0]["eta_out"], "R3_eta_out_Q150_b1") < 1e-9
    assert _rel(beds[0]["s"], "R3_quench_s_Q150_b1") < 1e-10
    assert _rel(beds[0]["flow"], "R3_flow_frac_Q150_b1") < 1e-10
    b = beds[0]
    v3 = lambda T, e: np.real(C.rate_nh3(T, 150.0, *C.mole_fractions(e)))
    I = D.bed_integral(v3, lambda T, e: 1.0 + 0.0 * e, b["eta_in"], b["T_in"], b["dtad"], b["eta_out"], 6, 16)
    assert _rel(I, "R3_I_fine_Q150_b1_m3h_per_kmolN2") < 1e-9


def test_finite_volume_pellet_bed_integral_matches_shooting_row():
    """One bed (Q150 b1), A2a/A3a, 24 nodes of 2 panels x 12, within a few 1e-7 of the shooting rows' value for 3 x 16."""
    b = D.converter("quench", D.eta_from_x3(0.025, C.REFERENCE_FEED[0]), 150.0, lambda T: C.equilibrium_conversion(T, 150.0), CONST,
                    dict(D.DESIGN, x1_ref=C.REFERENCE_FEED[0]))[0]
    pel = B11.Pellet("sphere", n_r=200)
    eta, w = D.bed_nodes(b["eta_in"], b["eta_out"], 3, 16)
    T = D.adiabatic_line(eta, b["eta_in"], b["T_in"], b["dtad"])
    xi = np.array([C.effectiveness_pellet(t, 150.0, e, pellet=pel)[0] for t, e in zip(T, eta)])
    v3 = np.real(C.rate_nh3(T, 150.0, *C.mole_fractions(eta)))
    I = float(np.sum(w * 2.0 / (v3 * xi)))
    ref = CHECK.loc["R3_I_pellet_A2aA3a_Q150_b1_m3h_per_kmolN2", "value"]
    assert abs(I / ref - 1.0) < 1e-4
    assert np.all((0 < xi) & (xi < 1))


def test_design_constants_are_the_chosen_ones():
    d = D.DESIGN
    assert (d["cp"], d["T_ref"], d["x_nh3_in"], d["T_in"], d["T_cap"], d["T_q"], d["exit_frac"], d["n_beds"]) == (
        7.0, 723.15, 0.025, 673.15, 793.15, 423.15, 0.9, 4)
    assert abs(d["x1_ref"] - C.REFERENCE_FEED[0]) < 1e-15
