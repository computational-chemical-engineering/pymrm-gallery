"""Fast checks of model.py for page J6.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name, table="check_values.csv"):
    cv = load_data(table, page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_repaired_eq17():
    """The repaired formula against the check row and the pymrm layer."""
    ref, rtol = _check("eta_front")
    assert abs(M.eta_eq17(2.0, 0.5, 4.0) / ref - 1) <= rtol
    assert abs(M.layer_fv(80, 1.0, 2.0) / 2 / ref - 1) < 1e-3


def test_channel_march():
    """One coarse march of each rate law, against the exact first-order rate."""
    exact = M.Film().exact(1.0)[0]
    ch = M.CoatedChannel(40)
    assert abs(-np.log(ch.march(ch.strength(1.0), 0.01)) / 0.01 / exact - 1) < 1e-3
    sat = M.CoatedChannel(40, rate=M.saturating(10.0))
    assert sat.march(sat.strength(1.0), 0.01) < ch.march(ch.strength(1.0), 0.01) < 1


def test_decade():
    """Orders over the decade in the named case."""
    q = M.Film().span()
    for key, name in (("low", "order_decade_low"), ("high", "order_decade_high"), ("misfit", "misfit_decade")):
        ref, rtol = _check(name, "check_values_channel.csv")
        assert abs(q[key] / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: the Biot number for a decade near order 1/2."""
    assert abs(M.biot_for_decade() / load_claims(PAGE)["c7_biot"] - 1) < 1e-6
