"""Fast checks of model.py for page D3.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _printed():
    return M.printed_strings(load_data("korsten-1996-printed-tables.csv", page=PAGE, dtype=str))


def test_audit_check_values():
    """The Table 2 audit against the second route."""
    a = M.audit(_printed())
    for name in ("A_mu_common_noD1_lo_mPas", "A_GLi_common_hi", "A_c2star_10MPa_mol_per_cm3", "A_rhoL_eq24_26_gcc"):
        ref, rtol = _check(name)
        assert abs(a[name] / ref - 1.0) <= rtol


def test_fv_coarse_and_invariants():
    """The pymrm finite-volume model at N = 200 against the check table, with its invariants."""
    q = M.model_params(_printed())
    fv = M.TrickleBedFV(q, 200)
    fv.solve()
    ref, rtol = _check("F_base_S_out_N200_ppm")
    assert abs(fv.summary(extrema=False)["S_out"] / ref - 1.0) <= rtol
    inv4, inv2 = fv.invariants()
    assert max(abs(inv4).max(), abs(inv2).max()) < 1e-12


def test_second_route_and_stored_claim():
    """The scipy route at the standard run, and the page's stored Richardson outlet."""
    q = M.model_params(_printed())
    ref, rtol = _check("M_S_out_ppm")
    assert abs(M.s_ivp(q) / ref - 1.0) <= rtol
    stored = load_claims(PAGE)
    assert abs(stored["r2_S_out"] - ref) < 0.05


def test_model_params_refuses_temperature_without_kapp():
    """A changed T alone would change only the gas term: it is refused; with kapp it is accepted."""
    import pytest
    pr = _printed()
    with pytest.raises(ValueError, match="kapp"):
        M.model_params(pr, T=663.15)
    q = M.model_params(pr, T=663.15, kapp=M.model_params(pr)["kapp"])
    assert q["T"] == 663.15
    assert M.model_params(pr, T=M.T_K)["T"] == M.T_K
