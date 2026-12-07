"""Fast checks of model.py and closed_form.py for page C2.3 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402

DATA = HERE / "data"
CHECK = pd.read_csv(DATA / "check_values.csv").set_index("name")
PRINTED = pd.read_csv(DATA / "dyson-simon-1968-printed.csv", dtype=str, keep_default_na=False)
TABLE = pd.read_csv(DATA / "dyson-simon-1968-table1.csv")


def _b11():
    path = HERE.parent / "B1.1-thiele-weisz-hicks" / "model.py"
    spec = importlib.util.spec_from_file_location("b11_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["b11_model"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_rate_at_test_condition_matches_check_value():
    """The rate law at TC (225 atm, 700 K, eta = 0.15) reproduces the independently computed rate."""
    x = M.mole_fractions(0.15)
    v = float(M.rate_nh3(700.0, 225.0, *x))
    assert abs(v / CHECK.loc["R1_V3_TC_kmol_m3bed_h", "value"] - 1.0) < 1e-10


def test_shooting_xi_at_test_condition_matches_check_value():
    """The shooting route reproduces xi at TC from the check values."""
    xi = cf.xi_shooting(M.pellet_problem(700.0, 225.0, 0.15))
    assert abs(xi / CHECK.loc["R2_xi_TC", "value"] - 1.0) < 1e-9


def test_finite_volume_xi_matches_shooting_within_grid_error():
    """B1.1's Pellet on the mapped problem, 200 cells, is second order from the shooting value."""
    pel = _b11().Pellet("sphere", n_r=200)
    xi, y, setup = M.effectiveness_pellet(700.0, 225.0, 0.15, pellet=pel)
    assert 0.0 < y.min() < y.max() < 1.0
    assert abs(xi - CHECK.loc["R2_xi_TC", "value"]) < 2e-5
    assert setup.phi2 > 0.0


def test_eq39_rejects_unprinted_pressures_and_matches_check_value():
    assert abs(float(M.effectiveness_eq39(700.0, 0.15, 225, TABLE)) / CHECK.loc["R3_xi39_T700_eta0p15_P225", "value"] - 1.0) < 1e-11
    try:
        M.effectiveness_eq39(700.0, 0.15, 200, TABLE)
    except ValueError:
        pass
    else:
        raise AssertionError("a pressure outside Table I must raise")


def test_typed_constants_equal_the_printed_strings():
    """Every typed constant lies within half a unit of the last digit of its printed CSV string."""
    n = 0
    for r in PRINTED.itertuples():
        if r.item in M.CONSTANTS:
            n += 1
            assert cf.printed_equal(M.CONSTANTS[r.item], r.printed, r.item), (r.item, r.printed, M.CONSTANTS[r.item])
    assert n >= 35
    t = M.table1_as_dict(TABLE)
    for k in range(7):
        assert float(f"{t[225][k]:.8g}") == float(pd.read_csv(DATA / "dyson-simon-1968-table1.csv", dtype=str).iloc[1][f"b{k}"])
