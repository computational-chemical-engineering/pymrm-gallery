"""Fast checks of model.py for page C2.28 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
K50 = load_data("noureddini-zhu-1997-table2.csv", page=PAGE).without_shunt.to_numpy(float)[:6]
E62 = load_data("noureddini-zhu-1997-table1.csv", page=PAGE).E_n0_cal_mol.to_numpy(float)[:6]


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"])


def test_equilibrium_yields():
    """The algebraic root at 50 and 70 degC against the independent check rows."""
    assert abs(M.equilibrium(K50)[0] / _check("yeq_50") - 1) < 1e-10
    for tag, s in (("p", M.PRINTED), ("m", M.MINUS)):
        assert abs(M.equilibrium(M.constants(70, K50, E62, s))[0] / _check(f"yeq_70_{tag}") - 1) < 1e-10


def test_time_to_yield_and_stored_claim():
    """One fast solve against the check row and the stored claim."""
    t = M.time_to_yield(70, 0.7, K50, E62, M.MINUS)
    assert abs(t / _check("t70_70_m") - 1) < 1e-6
    assert abs(t / load_claims(PAGE)["r3_t70_70_minus"] - 1) < 1e-6


def test_wrong_use_raises():
    """Outside the measured temperatures, and a target above the equilibrium yield."""
    with pytest.raises(ValueError, match="outside"):
        M.time_to_yield(80, 0.7, K50, E62, M.MINUS)
    with pytest.raises(ValueError, match="equilibrium"):
        M.time_to_yield(50, 0.9, K50, E62, M.MINUS)


def test_balances():
    """The march keeps the glycerides and ester plus methanol."""
    s = M.March(M.constants(70, K50, E62, M.MINUS), M.time_grid(50.0, 60))
    assert s.balance_error() < 1e-12
    assert np.all(s.u > -1e-12)
