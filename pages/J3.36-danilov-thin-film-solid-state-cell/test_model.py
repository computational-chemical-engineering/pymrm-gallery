"""Fast checks of model.py for page J3.36 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
FIGURE = M.Film(kr=0.90e-6)


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"])


def test_two_species_against_collocation():
    """One march of the two-species model on 40 cells: the total loss at 50 s."""
    tr = M.TwoSpecies(FIGURE, 40).march(5.12, 50.0, 80)
    assert abs(tr.tot[-1] / _check("eta_total_kr100_50s_mV") - 1) < 3e-3
    assert tr.current_error < 1e-9


def test_reduction_and_depletion():
    """The paper's reduction and the depletion time at the printed constant."""
    tr = M.reduced_march(M.Film(), 5.12, 50.0)
    assert abs(tr.tot[-1] / _check("eta_total_krprinted_50s_mV") - 1) < 1e-3
    assert abs(M.depletion_time(M.Film(), 5.12, 75.0) / _check("depletion_time_krprinted_s") - 1) < 1e-4


def test_limiting_current():
    """Quadrature against the check table, and square-root growth for a thick film."""
    assert abs(M.limiting_current(FIGURE) / _check("limiting_current_kr100_A_m2") - 1) < 1e-5
    thick = replace(FIGURE, L=1e-5)
    ratio = M.limiting_current(replace(thick, kr=4 * thick.kr)) / M.limiting_current(thick)
    assert abs(ratio - 2) < 1e-6


def test_stored_claim():
    """A stored claim: the largest steady current in C."""
    assert abs(M.limiting_current(FIGURE) / M.A_PER_C / load_claims(PAGE)["c11_rate_figure"] - 1) < 1e-6
