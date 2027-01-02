"""Fast checks of model.py and closed_form.py for page J2.1 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
P = cf.PAR


def test_exact_moments_of_case_d_match_the_check_values():
    """The characteristics solution at tau = 12 (R = 5) gives the check moments."""
    for n in (-1, 0, 1, 2, 3, 4):
        assert abs(cf.m_D(n, P["tau_D"]) / CHECK.loc[f"R1_D_m{n}_exact_tau12", "value"] - 1.0) < 1e-10


def test_finite_volumes_at_h64_reproduce_the_check_values():
    """One exact-in-time finite-volume solve per case at the coarsest level, moments by exact cell integrals."""
    for case, tau in (("D", P["tau_D"]), ("L", P["tau_L"])):
        fb = M.FVBalance(case, 64, P)
        f = fb.solve_exact_time(tau)
        for n in (-1, 1, 3):
            assert abs(fb.moment(f, n) / CHECK.loc[f"R1_FV_{case}_h64_m{n}", "value"] - 1.0) < 1e-8
        assert abs(fb.moment(f, 0) / tau - 1.0) < 1e-10


def test_leading_closure_miss_at_the_test_time_against_the_check_value():
    """Eq 3.12 in the closed system at tau = 12 reproduces the stored first-moment miss."""
    t = np.array([P["tau_D"]])
    m1, _ = cf.solve_closed(t, 2, par=P)
    e1 = m1[0] / cf.m_D(1, t[0]) - 1.0
    assert abs(e1 - CHECK.loc["R3_e1_l2_tau12", "value"]) < 1e-7


def test_printed_a13_loses_mu0_and_the_corrected_form_returns_it():
    """On the Gamma + k3 L3 density A.13 as printed misses mu0 by more than 1e-3 and the corrected form does not."""
    tmu = cf.laguerre_test_density(P)
    a, lam = cf.gamma_params(tmu[0], tmu[1], tmu[2])
    k3 = cf.k_n(3, [tmu[0], tmu[1], tmu[2], tmu[3]], a, lam)
    assert abs(cf.a13(0, tmu[0], {3: k3}, a, lam) / tmu[0] - 1.0) < 1e-10
    assert abs(cf.a13(0, tmu[0], {3: k3}, a, lam, printed=True) / tmu[0] - 1.0) > 1e-3


def test_backward_euler_step_is_linear_and_converges():
    """One implicit run on a coarse grid converges with every Newton solve checked; the count stays at two."""
    fb = M.FVBalance("D", 16, P)
    f, nit = fb.solve_implicit(P["tau_D"], 48)
    assert nit <= 2 and abs(fb.moment(f, 0) / P["tau_D"] - 1.0) < 1e-9


def test_an_unknown_closure_is_refused():
    """``solve_closed`` has levels 2 and 3 and two closure names; anything else raises."""
    for kw in ({"level": 4}, {"closure": "lognormal"}):
        with pytest.raises(ValueError, match="no closure"):
            cf.solve_closed([P["tau_D"]], par=P, **kw)
