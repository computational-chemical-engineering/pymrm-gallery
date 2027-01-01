"""Fast checks of model.py and closed_form.py for page D2.4 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402

DATA = HERE / "data"
CHECK = pd.read_csv(DATA / "check_values.csv").set_index("name")
TABLE_STR = pd.read_csv(DATA / "uppal-1974-table1.csv", dtype=str, keep_default_na=False)


def test_corrected_eq10_fold_matches_check_values():
    """Eqs 10 and 11 at the test condition P reproduce the two folds and the Da of the first fold of the second route."""
    m = cf.m_eq10(M.TEST_PAR)
    assert abs(m[0] / CHECK.loc["P_m1", "value"] - 1.0) < 1e-11
    assert abs(m[1] / CHECK.loc["P_m2", "value"] - 1.0) < 1e-11
    assert abs(cf.Da_eq8(m[0], M.TEST_PAR) / CHECK.loc["P_Da1", "value"] - 1.0) < 1e-11


def test_printed_eq10_fold_exceeds_one():
    """Eq 10 with its printed leading 2 puts the upper fold above a conversion of 1."""
    assert cf.m_eq10(M.TEST_PAR, printed_factor_2=True)[1] > 1.0


def test_hopf_point_matches_route_2_roots_of_the_trace():
    """Eq 23's lower root is the first root of tr J along the branch of the complex-step Jacobian."""
    s = cf.s_eq23(M.TEST_PAR)
    r = cf.hopf_route2(M.TEST_PAR, 600)
    assert len(s) == len(r) == 2
    assert abs(s[0] / r[0] - 1.0) < 1e-9 and abs(s[1] / r[1] - 1.0) < 1e-9


def test_crank_nicolson_step_count_against_solve_ivp():
    """Four coarse Crank-Nicolson periods of case 6 at Da = 0.320 stay within the second-order error of DOP853."""
    par = M.case_par(6)
    Da = 0.320
    xs = cf.steady_x1(par, Da)
    y_s, _ = M.branch_point(xs, par)
    y0 = np.array([xs + 0.2, y_s[1] + 1.0])
    n, T = 256, 2.7094
    Y, F, nit = M.cn_march(y0, Da, par, T / n, 4 * n)
    assert len(Y) == 4 * n + 1 and nit <= 10
    ref = solve_ivp(lambda t, y: M.rhs(y, Da, par), (0.0, 4 * T), y0, method="DOP853", rtol=1e-11, atol=1e-13)
    assert np.max(np.abs(Y[-1] - ref.y[:, -1])) < 5e-3


def test_typed_constants_equal_the_printed_strings():
    """The typed (beta, B) of the seven cases equal the printed Table 1 strings within half a unit of the last digit."""
    for r in TABLE_STR.itertuples():
        beta, B = M.CASES[int(r.case)]
        assert cf.printed_equal(beta, r.beta) and cf.printed_equal(B, r.B), r


def test_gamma_infinity_hopf_points_do_not_depend_on_the_coolant_temperature():
    """At gamma -> infinity Eq 23's roots are the roots of tr J of the model for any x2c, and so is the region."""
    for x2c in (-2.0, 1.5):
        par = {"gamma": np.inf, "x2c": x2c, "beta": 3.0, "B": 19.0}
        s, r = cf.s_eq23(par), cf.hopf_route2(par, 600)
        assert len(s) == len(r) == 2
        assert max(abs(a / b - 1.0) for a, b in zip(s, r)) < 1e-9
        assert cf.region_at(par) == "IV"


def test_cold_coolant_tank_in_region_I_of_the_limit_can_oscillate():
    """beta = 3, B = 10: region I at gamma -> infinity, region V at gamma = 20 with x2c = -4."""
    par = {"gamma": 20.0, "x2c": -4.0, "beta": 3.0, "B": 10.0}
    assert cf.region_at({**par, "gamma": np.inf}) == "I"
    assert cf.region_at(par) == "V"


def test_steady_states_refuses_a_state_outside_its_scan():
    """A hot state with 1 - x1 below 1e-9 raises instead of being left out."""
    with pytest.raises(ValueError, match="outside the scan"):
        M.steady_states(0.05, {"gamma": np.inf, "x2c": 0.0, "beta": 0.1, "B": 28.0})
