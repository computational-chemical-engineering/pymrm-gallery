"""Fast checks of model.py for page B1.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _samples():
    t1, t3 = (load_data(f"feng-stewart-1973-table{i}.csv", page=PAGE, dtype=str, keep_default_na=False) for i in (1, 3))
    return M.samples(t1, t3)


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_samples_are_keyed_by_experimenter():
    """Two different samples are called Solid 1."""
    S = _samples()
    assert len(S) == 18
    assert S["Cunningham Solid 1"].p[0] == 0.001 and S["Foster Solid 1"].p[0] == 1.0


def test_plate_against_check_row():
    """One plate solve: Harshaw, 10 atm, 0.1 atm difference."""
    N = M.harshaw_plate(_samples(), M.Gas(), 10.0)
    for value, species in zip(N, ("NHeL", "NN2L")):
        ref, rtol = _check(f"plate_harshaw_10atm_dp0.1_{species}")
        assert abs(value / ref - 1) <= rtol


def test_range_holds_the_reference_fit():
    """The two-radius fit is one of the distributions the linear programme ranges over."""
    s = _samples()["Cadle Harshaw"]
    low, high = M.sample_range(s)
    assert low < M.implied_beta(s.fits["two"]) < high
    ref, rtol = _check("lp_max_Cadle_Harshaw")
    assert abs(high / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: implied permeabilities, largest ratio."""
    r = M.study_implied(_samples())
    assert np.isclose(r["ratio_max"], load_claims(PAGE)["ratio_max"], rtol=1e-9)


def test_gas_pair_order():
    """p* belongs to the lighter gas, so the pair is named lighter gas first."""
    with pytest.raises(ValueError):
        M.Gas(replace(M.C0, pair=("N2", "He")))
