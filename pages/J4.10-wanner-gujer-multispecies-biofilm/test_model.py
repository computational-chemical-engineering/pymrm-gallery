"""Fast checks of model.py for page J4.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_coarse_film_against_check_values():
    """Case 1 to 6 d on 28 cells: thickness and surface composition, second-order errors only."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name").value
    film, u, _ = M.grow(M.CASE1, 6.0, 28, 0.08)
    look = film.look(u)
    assert abs(look["J"][1] / cv["case1_6d_j2"] - 1) < 1e-2
    assert np.abs(look["f1"][0] - M.uniform_film(M.CASE1, 6.0)[0]).max() < 1e-3
    assert abs(look["sumf"]) < 1e-12


def test_support_condition():
    """Equal net growth rates at the closed-form organics concentration."""
    p = M.CASE3
    s1 = M.support_S1(p, 10.0)
    h1, h2 = p.mu[0] * s1 / (p.Ks[0] + s1), p.mu[1] * 10.0 / (p.Ks[1] + 10.0)
    assert abs((h1 - p.b[0]) - (h2 - p.b[1])) < 1e-12


def test_stored_claim():
    """A stored claim: the terminal rate of thickening."""
    assert abs(M.terminal_wave(M.CASE1)["U"] * 1e6 / load_claims(PAGE)["c13_U"] - 1) < 1e-6
