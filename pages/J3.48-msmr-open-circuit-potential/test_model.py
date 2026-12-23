"""Fast checks of model.py for page J3.48 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _config():
    t = load_data("verbrugge-2017-table1.csv", page=PAGE)
    return M.Config({k: g[["U0_V", "X", "omega"]].to_numpy() for k, g in t.groupby("material", sort=False)})


def test_isotherm_against_check_rows():
    """Occupancy, slope and chi of Table I graphite at 0.100 V."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
    g = _config().iso()
    assert abs(g.x(0.1 * g.f) / cv["g_x_U0p100"] - 1) < 1e-9
    assert abs(g.slope(0.1) / cv["g_mdxdU_U0p100_perV"] - 1) < 1e-9
    assert abs(g.chi(0.1 * g.f) / cv["g_chi_U0p100"] - 1) < 1e-9


def test_one_gallery_is_fick():
    """One fast solve: a single gallery reads omega times D0 in both directions."""
    one = M.Isotherm([[0.1, 1.0, 0.5]])
    D = M.solve(one, [0.12, 0.08], [0.08, 0.12], 30, 60)
    assert np.abs(D[:, 1:] / 0.5 - 1).max() < 5e-3


def test_stored_claim():
    """A stored claim: the span of chi between 0.05 and 0.25 V."""
    (lo, _), (hi, _) = _config().iso().chi_range(0.05, 0.25)
    assert abs(hi / lo / load_claims(PAGE)["chi_span"] - 1) < 1e-7
