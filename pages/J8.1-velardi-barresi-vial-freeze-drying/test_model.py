"""Fast checks of model.py for page J8.1 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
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


def test_quasi_steady_against_check_rows():
    """Table 3, cases 1 and 2, against the independent check rows."""
    for model in ("I", "II", "IIb"):
        q = M.quasi_steady_drying(M.Vial(), model)
        for key, tag in (("time", "time_h"), ("Tmax", "Tmax_K")):
            ref, rtol = _check(f"qs_TC_{model}_{tag}")
            assert abs(q[key] / ref - 1) <= rtol


def test_transient_coarse_grid():
    """One fast solve: 20 cells per layer give the collocation drying time to 1e-4."""
    ref, _ = _check("tr_TC_wall_time_h")
    assert abs(M.FrontFixedVial(M.Vial(), 20).run(60)["time"] / ref - 1) < 1e-4


def test_too_few_steps_raise():
    """A last step past the bottom is refused, not extrapolated."""
    with pytest.raises(RuntimeError, match="more steps"):
        M.FrontFixedVial(M.Vial(), 10).run(30)


def test_stored_claim():
    """A stored claim: the coefficient of the total heat."""
    assert abs(M.mean_coefficients(M.Vial())[1] / load_claims(PAGE)["c6_Kv_heat"] - 1) < 1e-9
