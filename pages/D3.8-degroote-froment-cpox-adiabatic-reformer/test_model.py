"""Fast checks of model.py and studies.py for page D3.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import Printed, T_ad_eq_nested, Thermo, adiabatic_equilibrium, march, spline_peak  # noqa: E402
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


def test_adiabatic_equilibrium_rejects_inerts():
    """An air feed (N2) raises instead of returning a temperature without the nitrogen in the products."""
    th, _ = _setup()
    with pytest.raises(ValueError, match="N2"):
        adiabatic_equilibrium(th, {"CH4": 1.0, "O2": 0.598, "N2": 2.25}, 25.331, th.K_janaf)


@pytest.mark.parametrize("o2, h2o, T_ref", [(0.40, 0.0, None), (0.45, 0.0, None), (0.50, 0.0, 1347.87),
                                            (0.35, 0.1, None), (0.60, 0.5, None)])
def test_adiabatic_equilibrium_oxygen_lean_feeds(o2, h2o, T_ref):
    """Feeds with fewer oxygen than carbon atoms and near them, by two routes (808 K, 25 bar).

    1347.87 K: the JANAF tables interpolated by a script that shares no code with this page.
    """
    th, _ = _setup()
    n0 = {"CH4": 1.0, "O2": o2, "H2O": h2o}
    T, n, _ = adiabatic_equilibrium(th, n0, 25.0, th.K_janaf)
    assert abs(T - T_ad_eq_nested(th, n0, 25.0, th.K_janaf)) < 1e-6
    assert all(v > 0 for v in n.values())
    assert abs(n["CO"] + 2 * n["CO2"] + n["H2O"] - 2 * o2 - h2o) < 1e-9
    if T_ref is not None:
        assert abs(T - T_ref) < 0.05


@pytest.mark.parametrize("o2", [0.0, 2.2])
def test_adiabatic_equilibrium_says_when_it_fails(o2):
    """Without oxygen, or with more than total combustion takes, the error names the reason."""
    th, _ = _setup()
    with pytest.raises(ValueError, match="too rich or too lean in oxygen"):
        adiabatic_equilibrium(th, {"CH4": 1.0, "O2": o2}, 25.0, th.K_janaf)


def test_run_cache_keeps_conditions_apart():
    """A run at another feed temperature, pressure or bed density is not served from the cache."""
    th, pr = _setup()
    m = S.plugflow(th, pr, load_data("xu-froment-1989-parameters.csv", page="C2.1-xu-froment-smr"))
    keys = {S._key(x) for x in (m, replace(m, T0=650.0), replace(m, p=10.0), replace(m, rho_b=900.0))}
    assert len(keys) == 4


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
