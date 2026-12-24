"""Fast checks of model.py for page E2.13 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
C = M.Config()


def _check(name, x):
    row = load_data("check_values.csv", page=PAGE).set_index("name").loc[name]
    assert abs(x / float(row["value"]) - 1) <= float(row["rtol"]), name


def test_curve_and_collected_product():
    """Eq. 17, its maximum and the collected yields against the independent check rows."""
    _check("y2_max_exp", M.optimum(C.re)[1])
    _check("collected_exp_y2", M.collected(C.exp, C.re, 5.0, 1 / 12)[1])
    _check("collected_max_pow_y2", M.best(C.pow, C.rp, 1 / 6)[2])
    _check("collected_y2_at_half_exp_10min", M.at_conversion(C.exp, C.re, 1 / 6)[0])


def test_pymrm_bed():
    """One fast solve: the extrapolated collected yield meets the quadrature."""
    v = [M.solve_beds(C.exp, C.re, 5.0, 1 / 12, n, "collected")[1] for n in (50, 100)]
    assert abs(2 * v[1] - v[0] - M.collected(C.exp, C.re, 5.0, 1 / 12)[1]) < 1e-4


def test_any_decay_law():
    """A law given by its rate alone gets its integral by quadrature."""
    law = M.Decay(C.exp.rate)
    assert abs(law.integral(1 / 6) / C.exp.integral(1 / 6) - 1) < 1e-10


def test_stored_claim():
    """A stored claim: gasoline collected at 50 wt% conversion in 10 min."""
    assert abs(M.at_conversion(C.exp, C.re, 1 / 6)[0] / load_claims(PAGE)["h_exp"] - 1) < 1e-6
