"""Fast checks of model.py for page J1.16 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_isotherm_and_work():
    """Closed forms against the independent check rows."""
    par, c = M.Params(), M.BAR / (M.R * 298.15)
    h1, h2, _, _ = par.henry(0.15 * c, 0.85 * c, 298.15)
    for name, value in (("iso_q_co2_feed", h1 * 0.15 * c), ("iso_q_n2_feed", h2 * 0.85 * c), ("work_J_mol_0.02", par.ideal_work(50.0))):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol


def test_periodic_cycle():
    """One fast solve: design V on 41 steps per cycle, near the extrapolated value, with a closed CO2 balance."""
    fields = M.solve_point(M.VACUUM, levels=(1,))["fields"]
    ref, _ = _check("css_V_purity")
    assert abs(fields["purity"] / ref - 1) < 0.01
    assert abs(fields["balance"]) < 1e-6


def test_reuse_function():
    """The stored works give the turning ratio of the page, and wrong inputs raise."""
    out = M.compare_routes(0.50, 0.72)
    assert out["verdict"] == "vacuum only"
    assert abs(out["turning_ratio"] / load_claims(PAGE)["turn_ratio"] - 1) < 0.01
    for bad in ((50, 72), (0.3, 0.0), (0.3, 0.72, 1.2)):
        with pytest.raises(ValueError):
            M.compare_routes(*bad)
