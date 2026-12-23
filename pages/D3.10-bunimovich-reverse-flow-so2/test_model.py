"""Fast checks of model.py for page D3.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402
import variant_sets as V  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_closed_forms_and_stored_claim():
    """Equilibrium constants and the adiabatic exit against the second route and the stored claims."""
    k = V.rate_sets()["repaired"]
    for name, x in (("cf_Kp770_printed", M.kp_rates(M.K_PRINTED)), ("cf_Kp770_plateau", M.kp_rates(k)),
                    ("cf_exit420_X_plateau", M.adiabatic_exit(k)[0])):
        ref, rtol = _check(name)
        assert abs(x / ref - 1) <= rtol
    ratio = M.kp_rates(M.K_PRINTED) / M.kp_froment(M.T_REF)
    assert abs(ratio / load_claims(PAGE)["kp_ratio_770K"] - 1) < 1e-6


def test_half_cycle_balance():
    """One half-cycle on a coarse grid: SO2 + SO3 balance with storage, and a hot bed that converts."""
    bed = M.Bed(M.Case(k=V.rate_sets()["repaired"], n=40, nt=16))
    r = bed.half_cycle(bed.initial())
    assert abs(r["closure"]) < 1e-11
    assert 50 < r["X"] < 100


def test_steady_bed_reaches_equilibrium():
    """Without reversal and fed at 420 C the bed ends at the closed-form adiabatic equilibrium."""
    k = V.rate_sets()["repaired"]
    _, out = M.Bed(M.Case(k=k, n=60, T_in=420.0 + M.KELVIN)).steady()
    assert abs(1 - out[1] - M.adiabatic_exit(k)[0]) < 1e-3
