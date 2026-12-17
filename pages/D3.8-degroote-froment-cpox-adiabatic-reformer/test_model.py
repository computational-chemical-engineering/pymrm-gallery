"""Fast checks of model.py and studies.py for page D3.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import Printed, Thermo, adiabatic_equilibrium, march, spline_peak  # noqa: E402
import studies as S  # noqa: E402

PAGE = HERE.name


def _setup():
    th = Thermo(load_data("nist-webbook-shomate.csv", page=PAGE), load_data("nist-janaf-tables.csv", page=PAGE))
    pr = Printed(load_data("degroote-1996-printed-tables.csv", page=PAGE, dtype=str))
    return th, pr


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_closed_forms_against_check_values():
    """R1-R3 closed forms against the second route."""
    th, pr = _setup()
    cv = {**S.r1_audit(pr)[0], **S.r2_fingerprint(th, pr)[0]}
    for name in ("A_VDR_f1_Cbal_recomputed", "Q_BV_f1_smr_xf", "Q_b2_common_interval_lo"):
        ref, rtol = _check(name)
        assert abs(cv[name] / ref - 1.0) <= rtol


def test_adiabatic_equilibrium_newton():
    """R4: the monolithic newton at the test condition."""
    th, pr = _setup()
    T, _, res = adiabatic_equilibrium(th, pr.feed_moles("1"), pr.f("T4", "1", "p_t_out"), th.K_janaf)
    ref, rtol = _check("E_feed1_Tad_eq_K")
    assert res.success and abs(T / ref - 1.0) <= rtol


def test_march_coarse_and_stored_claim():
    """R5: the VDR march at N = 1600 near the Radau peak; one stored claim."""
    th, pr = _setup()
    xf = load_data("xu-froment-1989-parameters.csv", page="C2.1-xu-froment-smr")
    m = replace(S.plugflow(th, pr, xf), n_red=12, L=3.0)
    mr = march(m, 1600)
    ref, _ = _check("P_VDR_Tmax_K")
    assert abs(spline_peak(mr.z_c, mr.T, m.L)[1] - ref) < 5.0
    assert mr.H_residual() < 1e-12
    stored = load_claims(PAGE)
    assert abs(stored["r4_Tad1"] - _check("E_feed1_Tad_eq_K")[0]) < 1e-6
