"""Fast checks of model.py for page I1.32 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_base_bed():
    """The bed-and-bead model at 2 uL/min against the independent check row."""
    ref, rtol = _check("km_app_model_base_Q2_mM")
    assert abs(M.BedAndBead(M.Bed(), M.FEEDS["GA"], 80, 8).km_app(2.0) / ref - 1) <= rtol


def test_plug_flow_identity():
    """Without a film the paper's fit returns the Michaelis constant that was put in."""
    for flow in M.FLOWS:
        assert abs(M.film_km_app("ERY", 0.28, 46.0, np.inf, flow) / 46.0 - 1) < 1e-10


def test_third_reaction_feeds():
    """Feeds of a reaction that is not in FEEDS: the exact film integral against a bead with no internal resistance."""
    feeds, capacity, km, film = [8.0, 4.0, 2.0, 1.0], 2.0, 5.0, 0.02
    bed = M.Bed(capacity=capacity, km=km, diff_bead=1e-6)
    ref = M.BedAndBead(bed, feeds, 80, 8).km_app(5.0, film)
    value = M.film_km_app(None, capacity, km, film, 5.0, feeds=feeds)
    assert value > 1.1 * km and abs(value / ref - 1) < 1e-2


def test_stored_claim():
    """A stored claim: the change of the base bed."""
    low, high = M.change(M.make_model(M.BASE, M.make_bed(M.BASE, "GA"), "GA"))
    assert abs((low - high) / load_claims(PAGE)["film_GA_change"] - 1) < 1e-4
