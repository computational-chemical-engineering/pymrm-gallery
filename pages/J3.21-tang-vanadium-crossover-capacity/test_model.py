"""Fast checks of model.py for page J3.21 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name, x):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    assert abs(x / float(cv.loc[name, "value"]) - 1) <= float(cv.loc[name, "rtol"])


def test_two_routes_at_cycle_20():
    """The stepping route meets a check row; the exact route meets the same row."""
    cell = M.C0.cell("CMV", eta=0.9)
    _check("fig15_kept_pct", M.kept(M.march(cell, 20)["q"])[-1])
    _check("fig15_kept_pct", M.kept(M.exact_march(cell, 20)["q"][:, 0])[-1])


def test_level_and_its_absence():
    """One Newton solve gives the level of CMV; the closed form gives AMV none."""
    _check("CMV_x1_level_Nneg", M.level(M.C0.cell("CMV"))["n_neg"])
    assert M.closed_level(M.MEMBRANES["AMV"])["fraction"] < 0
    assert M.corner_gains(M.MEMBRANES["AMV"]).max() < 0


def test_stored_claim():
    """A stored claim: the level of CMV in Ah."""
    assert abs(M.level(M.C0.cell("CMV"))["q"] / load_claims(PAGE)["level_Ah_CMV"] - 1) < 1e-8
