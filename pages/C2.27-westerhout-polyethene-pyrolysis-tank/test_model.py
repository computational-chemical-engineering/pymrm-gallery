"""Fast checks of model.py for page C2.27 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_design_rules():
    """Shortages and conversions of the two rules against the independent rows."""
    d = M.tank_design(0.95, 29)
    for key, row in (("short_rate", "short_tank_rate_L29"), ("conv_rate", "conv_fixed_melt_rate_L29"),
                     ("conv_first", "conv_fixed_melt_first_L29")):
        ref, rtol = _check(row)
        assert abs(d[key] / ref - 1) <= rtol


def test_steady_tank_and_fixed_holdup():
    """The pymrm balance gives the closed form, steady and marched, on a short chain."""
    chain = M.ChainBalance(29, 300)
    assert abs(chain.melt(chain.tank(5.0)) / M.melt_tank(5.0, 29, 300) - 1) < 1e-10
    r = chain.fill_and_run(1.0)
    assert r["steady"] and abs(r["X"] - M.conversion_at_holdup(1.0, 29, 300)) < 1e-8


def test_wrong_inputs_stop():
    """Inputs without a steady tank raise."""
    for call in (lambda: M.conversion_at_holdup(2.2), lambda: M.tank_size(1.0, 5e-5), lambda: M.tank_size(0.9, 0.0),
                 lambda: M.tank_size(0.9, 5e-5, 29, 20.0)):
        with pytest.raises(ValueError):
            call()


def test_stored_claim():
    """A stored claim: the melt holdup for 95 % conversion."""
    data = M.Data(lambda name: load_data(name, page=PAGE))
    size = M.tank_size(0.95, M.bond_constant(data, "HDPE", 703.0)) / 60
    assert abs(size / load_claims(PAGE)["r2_melt_min"] - 1) < 1e-9
