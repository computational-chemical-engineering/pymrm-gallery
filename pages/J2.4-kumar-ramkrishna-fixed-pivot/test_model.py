"""Fast checks of model.py for page J2.4 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_rates_and_identities():
    """Eq. 15 with j = i equals Eq. 42 at s = 2; Eq. 15 as printed loses mass (check row)."""
    x = 2.0 ** np.arange(16)
    N = np.where(np.arange(16) < 12, 2.0 ** -np.arange(16), 0.0)
    d42 = M.FixedPivotAggregation(x, "sum", "01").rhs(N)
    assert np.max(np.abs(M.eq15_rhs(x, N, "sum", "i") - d42)) <= 1e-13 * np.max(np.abs(d42))
    ref, rtol = _check("B2_sum_eq15printed_dM1")
    assert abs(np.sum(x * M.eq15_rhs(x, N, "sum", "1")) / ref - 1) <= rtol


def test_test_value_solve():
    """The test condition: sum kernel, s = 2, numbers and mass, M2 ratio at N/N0 = 0.039."""
    x = M.grid_for(1e-3, 2.0 ** 44, top="ceil")
    agg = M.FixedPivotAggregation(x, "sum", "01")
    taus = [t for _, t in M.STATES_SUM]
    sol = agg.solve(M.project_eq44(x, "01"), taus[-1] / 2, t_eval=[t / 2 for t in taus])
    r = agg.moment(sol.y[:, 1], 2) / M.sum_moments(taus[1])[2]
    ref, rtol = _check("C2_sum_s2_p01_M2r_N0.039")
    assert abs(r / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: the breakage closed form at t = 10."""
    ref, _ = _check("A2_brk_N_t10")
    assert abs(load_claims(PAGE)["a2_N_t10"] / ref - 1.0) < 1e-9
