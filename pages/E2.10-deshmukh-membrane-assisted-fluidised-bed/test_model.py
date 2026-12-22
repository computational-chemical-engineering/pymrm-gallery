"""Fast checks of model.py for page E2.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_coupled_solve_against_check_rows():
    """Conversion and CO selectivity with and without staging, from the independent table."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name").value
    q = M.solve(M.Conditions(0.20, 10, [0.0, 0.4], [0.9, 0.8]))
    for i, lab in enumerate(("F0", "F40")):
        assert abs(q["X"][i] / cv[f"{lab}_X"] - 1) < 1e-8
        assert abs(q["SCO"][i] / cv[f"{lab}_SCO"] - 1) < 1e-8


def test_marched_tanks_and_balances():
    """The tanks solved one by one give the coupled solution; carbon and oxygen close."""
    c = M.Conditions(0.15, 6, 0.4, 0.9, 0.15)
    q = M.solve(c)
    assert abs(q["X"][0] - M.march_tanks(c)["X"][0]) < 1e-10
    assert max(np.abs(q["C"]).max(), np.abs(q["O"]).max()) < 1e-10


def test_stored_claims():
    """Stored claims: the gains with nitrogen and with air at the test condition."""
    d = M.sweep(pairs=[(0.20, 10)], x_m=(0.0, 0.21))["dY"][0]
    stored = load_claims(PAGE)
    assert abs(d[0] - stored["gain_n2_test"]) < 1e-6
    assert abs(d[1] - stored["gain_air_test"]) < 1e-6
