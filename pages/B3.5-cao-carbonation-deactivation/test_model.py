"""Fast checks of model.py and closed_form.py for page B3.5 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402
from gallery_utils import load_claims  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
C = cf.CONST


def _rel(a, name):
    return abs(a / CHECK.loc[name, "value"] - 1.0)


def test_closed_forms_match_check_values():
    assert _rel(cf.k6(C, 650), "R1_k6_T650") < 1e-11
    assert _rel(float(cf.e6(C, 650, 10)), "R1_X6_T650_N10") < 1e-11
    assert _rel(cf.n_pole(cf.k6(C, 725), cf.xr6(C, 725)), "R1_Npole_printed_sign_T725") < 1e-9


def test_level0_newton_march_matches_numpy_check_value():
    x = M.x_end(cf.k6(C, 650), cf.xr6(C, 650), 0.125, 10)
    assert _rel(x, "V_cn_X10_T650_h0.125") < 1e-9


def test_printed_sign_has_no_step_past_the_pole():
    K, xr = cf.k6(C, 650), cf.xr6(C, 650)
    try:
        M.march(K, xr, 0.125, 10, sign=1.0)
    except M.NoStep as e:
        assert e.n_reached < cf.n_pole(K, xr)
    else:
        raise AssertionError("the printed-sign march passed its pole")


def test_fit_law_recovers_the_law_and_scatter_free_points_keep_the_tie():
    c2 = dict(C, alpha_k=0.012, beta_r=2.1, E_h=27e3)
    n = np.arange(1.0, 11.0)
    pts = {t: (n, cf.e6(c2, t, n)) for t in (700, 620, 580, 510)}
    law = cf.fit_law(C, pts)
    assert max(abs(law[k] / c2[k] - 1.0) for k in ("alpha_k", "beta_r", "E_h")) < 1e-6
    assert cf.sum_squares(pts, cf.fit_each(pts)) < 1e-12


def test_stored_claim():
    stored = load_claims(HERE.name)
    assert abs(stored["r1_ak_br"] / (C["alpha_k"] * C["beta_r"]) - 1.0) < 1e-12
