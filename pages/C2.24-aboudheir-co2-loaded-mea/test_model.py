"""Fast checks of model.py for page C2.24 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name, file="check_values.csv"):
    cv = load_data(file, page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_speciation_and_law():
    """Bulk composition and rate law at 303 K, 5 mol/dm3, loading 0.3015."""
    b = M.speciation(303, 5, 0.3015)
    for k in ("MEA", "CARB", "H"):
        ref, rtol = _check(f"bulk_{k}_303_5M_0.3015")
        assert abs(b[k] / ref - 1) <= rtol
    ref, rtol = _check("kapp_0.3015")
    assert abs(M.law(303, b["MEA"], M.water(5, 0.3015)) / ref - 1) <= rtol


def test_flux_against_second_solver():
    """One extrapolated flux of the pymrm model against the independent integrator."""
    ref, rtol = _check("base_flux_0.3015", "check_values_baseline.csv")
    assert abs(M.extrapolated(303, 5, 0.3015) / ref - 1) <= rtol


def test_absorption_flux_refuses_wrong_input():
    """Outside the measured range and below the equilibrium pressure there is no flux to return."""
    with pytest.raises(ValueError, match="outside the range"):
        M.absorption_flux(353, 5, 0.3, 10.0, 0.1)
    with pytest.raises(ValueError, match="equilibrium"):
        M.absorption_flux(333, 5, 0.47, 10.0, 0.1)


def test_table_factor_keeps_the_total_mea():
    """Linear between the runs at one total MEA; a warning and nan outside the table."""
    table = {5: {303: [(0.1, 1.2), (0.3, 1.4)], 313: [(0.1, 1.4), (0.3, 1.6)]}}
    assert abs(M.table_factor(table, 308, 5, 0.2) - 1.4) < 1e-12
    for T, M0, alpha in ((308, 3, 0.2), (308, 5, 0.45), (323, 5, 0.2)):
        with pytest.warns(UserWarning, match="outside the runs"):
            assert M.table_factor(table, T, M0, alpha) != M.table_factor(table, 308, 5, 0.2)


def test_stored_claim():
    """A stored claim: the most that the law can give is the larger ratio of water or free MEA."""
    c = load_claims(PAGE)
    b = max(M.water(3, M.loading(t, 3, 2.1459), 1.0) / M.water(5, M.loading(t, 5, 2.0244), 1.0) for t in (293, 303, 313))
    assert abs(b / c["c4_bound_max"] - 1) < 1e-3
