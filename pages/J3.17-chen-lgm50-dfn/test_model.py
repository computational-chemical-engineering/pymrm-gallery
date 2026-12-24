"""Fast checks of model.py and closed_form.py for page J3.17 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402
import studies as S17  # noqa: E402
from gallery_utils import load_claims  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
RD = lambda n: pd.read_csv(HERE / "data" / f"chen-2020-{n}.csv", dtype=str)  # noqa: E731
S = cf.printed(RD("table7"), RD("table9"), RD("text-numbers"), RD("table6"))
PT = cf.parameters(S, "tuned")


def test_closed_forms_match_check_values():
    rows = cf.check_rows_closed(S)
    for name in ("A_Qn_window_tuned_Ah", "A_ocv100_printed_V", "A_k_n_printed_over_eq20", "A_tau_relax_p_s"):
        assert abs(rows[name] / CHECK.loc[name, "value"] - 1) <= CHECK.loc[name, "rtol"]


def test_short_discharge_conserves_salt_and_lithium():
    m = M.DFN(PT, f=1)
    r = m.march(PT["I1C"], 10.0, nodes=(600.0,), t_end=600.0)
    y0, y = m.initial(), r["y"]
    q = PT["I1C"] * 600.0 / M.F_CONST
    assert abs(m.salt(y) / m.salt(y0) - 1) < 1e-12
    assert abs((m.lithium(y0, "n") - m.lithium(y, "n")) / q - 1) < 1e-12
    assert abs(m.voltage(r["nodes"][600.0], PT["I1C"]) / CHECK.loc["B_1C_V_600s_V", "value"] - 1) < 2e-3   # f = 1 is not converged


def test_wrong_keywords_are_refused():
    """A misspelt key and a volume fraction in per cent raise an error."""
    for change in ({"Dn": 1e-14}, {"eps_n": 25.0}):
        with pytest.raises(ValueError):
            cf.parameters(S, "tuned", **change)


def test_other_material_functions_reach_the_model():
    """Own OCP and electrolyte functions passed as keywords, against hand formulas for linear OCPs."""
    un, up = lambda x, c: 0.3 - 0.2 * x, lambda x, c: 4.4 - 0.9 * x
    P = cf.parameters(S, "tuned", ocp_n=un, ocp_p=up, d_e=lambda c, P: 0.0 * c + 3e-10, sigma_e=lambda c, P: 0.0 * c + 1.0)
    r = S17.discharge(P, 1, 1.0, 20.0, t_end=600.0)
    q = r["I"] * 600.0 / M.F_CONST                                 # mol/m2 passed
    xn = P["xn100"] - q / (P["cmax_n"] * P["act_n"] * P["Ln"])
    xp = P["xp100"] + q / (P["cmax_p"] * P["act_p"] * P["Lp"])
    v0 = (4.4 - 0.9 * P["xp100"]) - (0.3 - 0.2 * P["xn100"])
    v_rest = (4.4 - 0.9 * xp) - (0.3 - 0.2 * xn)
    assert abs(r["model"].voltage(r["model"].initial(), 0.0) - v0) < 1e-12
    assert abs(cf.ocv_path(P, r["Q"]) - v_rest) < 1e-12
    assert abs(S17.rest(r, duration=36000.0, dt=600.0) - v_rest) < 1e-6
    # the electrolyte functions act: eq. 23 given as a function equals the default, a lower conductivity lowers V
    same = S17.discharge(dict(PT, d_e=lambda c, P: M.d_e(c, P)), 1, 1.0, 20.0, t_end=200.0)
    base = S17.discharge(PT, 1, 1.0, 20.0, t_end=200.0)
    low = S17.discharge(dict(PT, sigma_e=lambda c, P: 0.5 * M.sigma_e(c, P)), 1, 1.0, 20.0, t_end=200.0)
    slow = S17.discharge(dict(PT, d_e=lambda c, P: 0.5 * M.d_e(c, P)), 1, 1.0, 20.0, t_end=200.0)
    assert same["V"][-1] == base["V"][-1]
    assert low["V"][-1] < base["V"][-1] - 1e-3
    assert slow["ce_min"][-1] < base["ce_min"][-1] - 10.0


def test_stored_claim():
    stored = load_claims("J3.17-chen-lgm50-dfn")
    assert abs(stored["r2_Q_1C"] / CHECK.loc["B_1C_Qcut_Ah", "value"] - 1) < 1e-5
