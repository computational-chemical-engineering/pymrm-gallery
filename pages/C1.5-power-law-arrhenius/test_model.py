"""Fast checks of closed_form.py and model.py for page C1.5 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")["value"]


def _rows(name):
    with open(HERE / "data" / name, newline="") as f:
        return list(csv.DictReader(f))


def test_closed_form_matches_check_value():
    """The closed form at the book's printed law reproduces the independently computed outlet value."""
    c = cf.c_closed([300.0], math.log(0.005), 1.4)[0]
    assert abs(c / CHECK["P_closed_C_t300_mol_L"] - 1.0) < 1e-11


def test_example_31_fit_order_and_dof():
    """The nonlinear least-squares order of Example 3.1 matches the check value to 1e-9, with four degrees of freedom."""
    m = {}
    cf.r2(_rows("levenspiel-1999-ex3-1-batch.csv"), _rows("levenspiel-1999-ex3-1-fractional-life.csv"),
          _rows("levenspiel-1999-ex3-2-differential.csv"), cf.Cfg(), m)
    assert abs(m["R2_nls_n"] / CHECK["R2_nls_n"] - 1.0) < 1e-9
    assert m["R2_nls_dof"] == 4


def test_finite_volume_outlet_matches_closed_form_within_grid_error():
    """The upwind FV outlet on 60 cells is first-order close to the closed form and equals backward Euler."""
    tube = model.PlugFlow(0.005, 1.4, 10.0, 300.0, 60)
    faces = tube.faces(tube.solve())
    exact = cf.c_closed([300.0], math.log(0.005), 1.4)[0]
    assert abs(faces[-1] / exact - 1.0) < 0.05                       # coarse-grid error of a first-order scheme
    assert np.max(np.abs(faces / cf.be_run(60) - 1.0)) < 1e-10      # the same discrete equations
    assert abs(faces[-1] / CHECK["P_be_C_t300_n60"] - 1.0) < 1e-10
