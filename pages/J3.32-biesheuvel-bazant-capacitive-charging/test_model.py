"""Fast checks of model.py for page J3.32 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_paper_case_against_check_values():
    """One solve on 40 cells: charge, salt and current at t = 1 to 0.2 % of the spectral route."""
    ref = load_data("check_values.csv", page=PAGE).set_index("name").value
    case = M.Case()
    t = M.time_grid(case.eps, 1.0, 20)
    h = M.Electrode(case, 40).march(t)
    line = M.ConstantSaltLine(case, 40).march(t)
    for k in ("q", "w", "i"):
        assert abs(h[k][-1] / ref[f"full_{k}_t1"] - 1) < 2e-3
    assert abs(line["q"][-1] / ref["const_q_t1"] - 1) < 2e-3
    assert np.max(np.abs(h["passed_q"][1:] / h["stored_q"][1:] - 1)) < 1e-10


def test_wall_conduction_reduces_the_error():
    """The paper's pore ratio at one third: the stored claim, and a smaller error with wall conduction."""
    case = M.step_case(1 / 3)
    a = M.line_error(case)["max"]
    b = M.line_error(replace(case, wall=True))["max"]
    assert abs(a / load_claims(PAGE)["a_rule_paper"] - 1) < 1e-2
    assert 0 < b < a


def test_voltage_limit():
    """10 mM and 25 nm are the paper's example: eps = 0.121 and about 78 mV."""
    eps, mv = M.voltage_limit(10.0, 25.0)
    assert abs(eps - 0.121) < 5e-4
    assert abs(mv - 77.7) < 0.2
