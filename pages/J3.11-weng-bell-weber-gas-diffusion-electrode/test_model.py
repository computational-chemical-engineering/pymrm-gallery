"""Fast checks of model.py for page J3.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
    return float(cv.loc[name, "value"])


def test_flooded_state_against_collocation():
    """40 cells give the CO current of the independent route to 0.1 % and close charge and carbon."""
    q = M.GDE("flooded", n_cl=40).sweep([-1.6])[-1.6]
    assert abs(q["JCO"] / _check("F2_flooded_-1.6_JCO_mAcm2") - 1) < 1e-3
    assert abs(q["charge"]) < 1e-9 and abs(q["carbon"]) < 1e-9


def test_electrolyte_argument():
    """Twice the KHCO3 gives more CO current, and the default is 0.5 M."""
    half, default, one = (M.GDE("flooded", n_cl=40, **c).sweep([-1.6])[-1.6]["JCO"]
                          for c in (dict(c_salt=500.0), {}, dict(c_salt=1000.0)))
    assert half == default and one > 1.2 * default


def test_planar_maximum():
    """The planar CO current falls again with the reaction and rises to the end without it."""
    es = [-1.6, -1.7, -1.95]
    on, off = (M.Planar(M.Params(reaction=x), n=120).sweep(es) for x in (1.0, 0.0))
    assert M.largest_drop([on[e]["JCO"] for e in es]) > 0.9
    assert M.largest_drop([off[e]["JCO"] for e in es]) == 0.0


def test_stored_claim():
    """A stored claim: the bicarbonate supply F k c."""
    supply = 0.1 * M.F * M.Params().k_one * M.bulk(500.0)[1][1]
    assert abs(supply / load_claims(PAGE)["supply"] - 1) < 1e-9
