"""Fast checks of model.py for page B3.14 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_two_models_against_check_rows():
    """Second route at 831 K: oil and time of both models, and a stored value of the page."""
    f, o = M.march(M.Wood(831.0)), M.march(M.Wood(831.0), "outflow")
    for H, tag in ((f, "full"), (o, "simple")):
        for key, name in (("t95", "t95"), ("oil", "tar"), ("Pmax", "pmax")):
            ref, rtol = _check(f"{tag}_{name}_831")
            assert abs(H[key] / ref - 1) <= rtol
    stored = load_claims(PAGE)["cost_oil_831"]
    assert abs(100 * (o["oil"] - f["oil"]) / stored - 1) < 0.03


def test_pymrm_route_closes_the_mass():
    """A coarse solve with pymrm: the mass balance closes and the oil is within half a point."""
    H = M.Sphere([M.Wood(831.0)], 15).solve(tol=1e-2)[0]
    assert abs(H["open"]) < 1e-9
    assert abs(H["oil"] - _check("full_tar_831")[0]) < 5e-3


def test_self_check_warns():
    """No warning at the printed values; one for tight char, one for tight wood."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not M.without_pressure(M.Wood(831.0)).notes
    with pytest.warns(UserWarning, match="solve the full model"):
        M.without_pressure(M.Wood(879.0, perm_char=0.1))
    with pytest.warns(UserWarning, match="tighter than a tenth"):
        M.without_pressure(M.Wood(831.0, perm_wood=0.01))


def test_estimate_against_the_real_loss():
    """The oil lost is at most the estimate of the outflow model plus 0.1 point; one case with tight char."""
    w = M.Wood(831.0, perm_char=0.1)
    outflow = M.march(w, "outflow")
    loss, estimate = 100 * (outflow["oil"] - M.march(w)["oil"]), 100 * outflow["lost"]
    assert outflow["wood"][-1] < M.WOOD_LEFT
    assert 0.5 < loss <= estimate + 0.1
    assert estimate < 1.5 * loss


def test_unknown_furnace_needs_a_gas_temperature():
    with pytest.raises(ValueError, match="Tg is needed"):
        M.Wood(700.0)


def test_slow_cracking_and_millimetres_are_caught_before_a_solve():
    """Cracking slower than printed warns (also given through ``A``); a diameter in millimetres raises at once."""
    with pytest.warns(UserWarning, match="cracking slower than printed"):
        M.without_pressure(M.Wood(688.0, crack=0.0))
    slow = tuple(x * (0.1 if i >= 4 else 1.0) for i, x in enumerate(M.Wood().A))
    assert any("cracking slower" in t for t in M._range_notes(M.Wood(688.0, A=slow)))
    assert not M._range_notes(M.Wood(831.0, d=0.05, crack=3.0))
    with pytest.raises(ValueError, match="in metres"):
        M.without_pressure(M.Wood(831.0, d=25.4))


def test_cracking_rates_and_own_constants_warn():
    """The cracking rate itself is compared: a lower activation energy warns, printed constants and three times the rate do not."""
    low = tuple(120e3 if i >= 4 else e for i, e in enumerate(M.Wood().E))
    assert any("cracking slower" in t for t in M._range_notes(M.Wood(688.0, E=low)))
    assert not M._range_notes(M.Wood(831.0))
    assert not M._range_notes(M.Wood(879.0, crack=3.0))
    own = (1.2e10,) + M.Wood().A[1:]
    assert any("own rate constants" in t for t in M._range_notes(M.Wood(831.0, A=own)))
    with pytest.warns(UserWarning, match="own rate constants"):
        M.without_pressure(M.Wood(831.0, A=own))


def test_many_shells_for_a_large_sphere():
    """Above 50 mm fewer than 120 shells warn; 120 do not."""
    assert any("shells" in t for t in M._range_notes(M.Wood(879.0, d=0.1, crack=3.0)))
    assert not M._range_notes(M.Wood(879.0, d=0.1, crack=3.0), n=M.N_SHELLS_LARGE)
    assert not M._range_notes(M.Wood(879.0, d=0.0508))
