"""Fast checks of model.py and closed_form.py for page D2.4 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
    """Eqs 10 and 11 at the test condition P reproduce the two folds and the ignition point of the second route."""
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
