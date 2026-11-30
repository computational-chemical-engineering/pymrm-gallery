"""Fast checks of model.py for page D2.5 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
K = dict(nu18_c=0.89, nu18_m=0.41, nu19_c=1.75, nu19_m=0.49, nu19a_c=1.03, nu19a_m=0.59,
         pr_exp=1 / 3, krup_a=0.280, krup_b=0.757, krup_c=0.057)


def _groups():
    return M.bed_groups(15.0, 0.71, 0.38, 104.0, 40.0, K)


def test_eq15_groups():
    """1/Pe = 1/Pe0 + 1/St, the variance rate 2/Pe, and St = 6 (1 - eps) L/d beta0."""
    g = _groups()
    assert abs(1 / g["Pe"] - 1 / g["Pe0"] - 1 / g["St"]) < 1e-15
    assert abs(M.cumulant_rates(g["St"], g["Pe0"])[1] - 2 / g["Pe"]) < 1e-15
    assert abs(g["St"] - 6 * 104.0 * g["beta0"]) < 1e-9


def test_uniform_state_steady_and_energy_mean():
    """The inlet temperature everywhere is steady; the exit-curve mean is 1 for both models."""
    g = _groups()
    tp, op = M.TwoPhase(g["St"], g["beta0"], g["Pe0"], n=200), M.OnePhase(g["Pe"], n=200)
    assert tp.steady_residual() < 1e-10 and op.steady_residual() < 1e-10
    assert abs(tp.exit_moments()[0] - 1) < 1e-10 and abs(op.exit_moments()[0] - 1) < 1e-10


def test_one_phase_variance_against_closed_form():
    """The one-phase exit variance from the moment solves approaches the closed form."""
    g = _groups()
    v = M.OnePhase(g["Pe"], n=2000).exit_moments()[1]
    assert abs(v / M.one_phase_exit_variance(g["Pe"]) - 1) < 1e-5


def test_stored_claim_reproduced():
    """The committed exit_var_two_phase_r40, to the grid error of one 7290-cell solve."""
    stored = load_claims(PAGE)["exit_var_two_phase_r40"]
    g = _groups()
    v = M.TwoPhase(g["St"], g["beta0"], g["Pe0"], n=7290).exit_moments()[1]
    assert math.isfinite(v) and abs(v - stored) < 1e-8
