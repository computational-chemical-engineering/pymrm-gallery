"""Fast checks of model.py for page F2.4 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402
import studies as S  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _p():
    return S.printed(load_data("krishna-sie-2000-printed-numbers.csv", page=PAGE, dtype=str))


def test_closures_and_limits():
    """Eq. 16, the rise velocity (B) and the well-mixed conversion against the check table."""
    p = _p()
    c = M.Case(p, S.C0)
    for name, val in (("alg_Dax_KS_7m_U035", c.dax), ("alg_B_U035_es030_vb", c.h["vb"]),
                      ("m_B_X_wellmixed", M.well_mixed(c)["chi"])):
        ref, rtol = _check(name)
        assert abs(val / ref - 1.0) <= rtol


def test_pymrm_coarse_level():
    """One pymrm solve at n = 200: closed balance and closeness to the check value."""
    c = M.Case(_p(), S.C0)
    fv = M.DispersedFV(c, 200).solve(M.DispersedFV(c, 200).guess_well_mixed(M.well_mixed(c)))
    r = fv.results()
    ref, _ = _check("m_B_X_DaxKS")
    assert abs(r["balance"]) < 1e-13
    assert abs(r["chi"] - ref) < 1e-3


def test_stored_claim():
    """The stored psi (reading B) against the check table's value."""
    ref, _ = _check("m_B_psi_DaxKS")
    assert abs(load_claims(PAGE)["psi_B"] - ref) < 1e-6


def test_well_mixed_physical_root():
    """At reading B, U 0.16 m/s and eps_s 0.30 the first start converges to x < 0: the guard takes the physical root."""
    from dataclasses import replace
    r = M.well_mixed(M.Case(_p(), replace(S.C0, U=0.16)))
    assert r["retries"] >= 1 and all(0.0 < v < 1.0 for v in r["x"])
    assert abs(r["chi"] - 0.89892) < 1e-4


def test_nonphysical_plug_root_raises():
    """E = 0 at U 0.30 m/s, eps_s 0.35: the well-mixed start raises, the 10 m2/s solution leads to the plug value."""
    from dataclasses import replace
    import pytest
    c = M.Case(_p(), replace(S.C0, U=0.30, eps_s=0.35))
    fv10 = M.DispersedFV(c, 400, 10.0)
    start = fv10.guess_well_mixed(M.well_mixed(c))
    fv = M.DispersedFV(c, 400, 0.0)
    with pytest.raises(RuntimeError, match="non-physical root"):
        fv.solve(start)
    assert abs(fv.solve(fv10.solve(start).u).results()["chi"] - M.plug_ivp(c)["chi"]) < 1e-3
    assert fv.u.min() > 0


def test_rate_as_measured():
    """The rate as measured is a third of the source's rate; at 0.35 m/s and eps_s 0.30 it gives 0.264 well mixed."""
    from dataclasses import replace
    c, cm = M.Case(_p(), S.C0), M.Case(_p(), replace(S.C0, a_fac=M.MEASURED))
    assert abs(c.r0 / cm.r0 - 3.0) < 1e-12
    assert abs(M.well_mixed(cm)["chi"] - load_claims(PAGE)["X_wm_meas_B"]) < 1e-6


def test_solids_fraction_beyond_eq9_raises():
    """Eq. 9 gives a negative small-bubble holdup above eps_s = 0.386: the closures raise."""
    import dataclasses
    import pytest
    with pytest.raises(ValueError, match="eps_s = 0.4"):
        M.Case(_p(), dataclasses.replace(S.C0, eps_s=0.40))
