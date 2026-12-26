"""Fast checks of model.py for page D2.3 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_data  # noqa: E402
from pymrm.checks import find_roots  # noqa: E402
from model import (ae_direct, ae_psi_c, crit_row, t_sens, tform_adjoint,  # noqa: E402
                   tform_forward, tube_hot_spot)

PAGE = HERE.name
T = (20.0, 0.75, 0.1)


def check_value(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_three_routes_at_T():
    """The march with the chain rule, eq. 16 and the adjoint agree on all five s*."""
    s, _, _ = t_sens(*T)
    _, sf = tform_forward(*T)
    _, sa = tform_adjoint(*T)
    assert np.max(np.abs(sf / s - 1)) < 1e-8 and np.max(np.abs(sa / s - 1)) < 1e-8
    ref, rtol = check_value("T_s_psi0")
    assert abs(s[0] / ref - 1) < rtol


def test_psi_c_check_value():
    """psi_c of the psi0 column (criterion 1) at T meets the second route's value."""
    r = crit_row(20.0, 0.1, cols=[0], find_roots=find_roots, n_scan=24)
    ref, rtol = check_value("T_psic_S_psi0")
    assert abs(r["crit"][0] / ref - 1) < rtol


def test_adler_enig_two_routes():
    """The 1982 construction and the direct criterion give the same psi_c at T."""
    pc = ae_psi_c(20.0, 0.1, find_roots=find_roots)
    pd, _ = ae_direct(20.0, 0.1, find_roots=find_roots, bracket=(0.4, 2.0))
    ref, rtol = check_value("T_psic_AE")
    assert abs(pc / ref - 1) < rtol and abs(pd / pc - 1) < 1e-7


def test_tube_forward_equals_adjoint():
    """The pymrm tube's discrete forward and adjoint sensitivities agree."""
    q = tube_hot_spot(*T, n_z=1000)
    assert np.max(np.abs(q["fwd"] / q["adj"] - 1)) < 1e-10


def test_ae_psi_c_nan_is_not_no_runaway():
    """At B = 6.7, eps = 0.1 the critical psi lies above the default window (nan there)."""
    assert np.isnan(ae_psi_c(6.7, 0.1, find_roots=find_roots))
    wide = ae_psi_c(6.7, 0.1, find_roots=find_roots, psi_hi=5e4)
    assert abs(wide - 100.9) < 0.1
