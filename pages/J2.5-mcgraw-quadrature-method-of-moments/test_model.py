"""Fast checks of model.py for page J2.5 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_table1_from_printed_moments():
    """PD (Eq. A5 corrected) on Table 1's printed moments gives its smallest node (check row)."""
    m = np.array([1.0, 5.0, 33.3333, 277.778, 2777.78, 32407.4])
    q = M.pd(m, 3, "corrected", scale=False)
    ref, rtol = _check("t1_B_r3")
    assert q["ok"] and abs(np.min(q["r"]) / ref - 1) <= rtol


def test_qmom_ode_equals_closed_form():
    """One fast solve: the QMOM moment ODE from the exact start equals the closed form."""
    r0, w0 = M.gauss_f0(3, M.C0.b)
    ts = np.array([0.0, 10.0, 20.0])
    m0 = M.qmom_closed(r0, w0, [0.0], range(6))[0]
    mq = M.qmom_ode(m0, 3, ts)
    mc = M.qmom_closed(r0, w0, ts, range(6))
    assert np.max(np.abs(mq / mc - 1)) < 1e-10
    ref, rtol = _check("ex_mu2_t20")
    assert abs(mq[-1, 2] / ref - 1) <= rtol


def test_constant_growth_rate():
    """Constant rate, ("lin", c0, 0): every node moves by c0 t, and both ODE routes agree."""
    law = ("lin", 0.1, 0.0)
    r0, w0 = M.gauss_f0(3, M.C0.b)
    ts = np.array([0.0, 10.0, 20.0])
    mc = M.qmom_closed(r0, w0, ts, range(6), law=law)
    assert np.allclose(mc[:, 1], 5.0 + 0.1 * ts, rtol=1e-12, atol=0.0)   # mean radius 5 um at t = 0
    mq = M.qmom_ode(mc[0], 3, ts, law=law)
    md, _ = M.dqmom_ode(r0, w0, ts, law=law)
    assert np.max(np.abs(mq / mc - 1)) < 1e-10 and np.max(np.abs(md / mc - 1)) < 1e-10


def test_stored_claim():
    """A stored claim: the largest |e1| of three-node QMOM."""
    E = M.Errors(M.C0, *M.gauss_f0(3, M.C0.b))
    ref = load_claims(PAGE)["c8_e1_absmax"]
    assert abs(abs(E.e(1.90139883137, 1)) / ref - 1.0) < 1e-7
