"""Fast checks of model.py for page C1.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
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


def test_well_mixed_rates():
    """Volcano top, level rate and a periodic state against the independent check rows."""
    ours = {"static_optimum_tof": M.static_optimum(M.BASE)[1], "plateau_0.6eV": M.plateau(M.BASE, M.Wave()),
            "tof_0.6eV_1e1Hz": M.periodic_mean(M.BASE, M.Wave(), 10.0)}
    for name, value in ours.items():
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol


def test_layer_against_first_integral():
    """One pymrm solve at 1e6 Hz on 20 and 40 cells, extrapolated, gives the closed limit."""
    fast = M.layer_fast(M.BASE, M.Wave(), M.LayerData())[0]
    assert abs(M.layer_rate(M.BASE, M.Wave(), M.LayerData(), 1e6) / fast - 1) < 1e-4


def test_run_reaches_its_own_rate():
    """Two routes to the same run: the rate after N cycles, and the cycles for that rate."""
    rate = M.stopped_run(M.BASE, M.Wave(), 1e7, 2e5)
    assert abs(M.cycles_to_yield(M.BASE, M.Wave(), 1e7, rate)["cycles"] / 2e5 - 1) < 1e-5


def test_supply_check():
    """The observed-rate form inverts the well-mixed form; impossible inputs raise; outside the test range warns."""
    wave = M.best_wave(M.BASE, 1.0)
    kept = M.part_kept(M.BASE, wave, 5.8)
    assert abs(M.part_kept_observed(M.BASE, wave, 5.8 * kept) / kept - 1) < 1e-9
    ok = dict(rate=5.0, n_sites=20.0, depth=1e-3, de=1e-7, temp=453.15, pressure=20.0)
    low, high = M.supply_check(**ok)["kept_fast"]
    assert 0 < low < high < 1
    for name in ok:
        with pytest.raises(ValueError, match=name):
            M.supply_check(**{**ok, name: -1.0})
    with pytest.warns(UserWarning, match="outside the tested range"):
        M.supply_check(**{**ok, "depth": 0.02})
    with pytest.raises(ValueError, match="without reactant"):
        M.supply_check(**{**ok, "depth": 0.2})


def test_stored_claim():
    """A stored claim: the part of the rate kept in the 0.5 mm layer."""
    kept = M.layer_fast(M.BASE, M.Wave(), M.LayerData())[0] / M.plateau(M.BASE, M.Wave())
    assert np.isclose(kept, load_claims(PAGE)["kept_layer"], rtol=1e-9)
