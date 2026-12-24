"""Fast checks of model.py for page J3.19 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_peaks_against_check_values():
    """One oven test at 150 degC by the uniform cell and by the resolved cell."""
    ref, rtol = _check("uniform_150_peak_degC")
    assert abs(M.uniform(M.Cell(), 150).T / ref - 1) <= rtol
    ref, _ = _check("resolved_150_surface_degC")
    assert abs(M.Resolved(M.Cell(), 150, 10).run().T - ref) < 0.02


def test_ovens_together_equal_ovens_apart():
    """Several ovens marched as one system give the same peaks as separate runs."""
    both = M.Resolved(M.Cell(), (149, 151), 5).run()
    for q, Tw in zip(both, (149, 151)):
        assert abs(q.T - M.Resolved(M.Cell(), Tw, 5).run().T) < 1e-4


def test_closed_estimate_refuses_large_biot():
    """The closed estimate stops outside the range in which it was compared with the resolved cell."""
    assert 0.19 < M.closed_shift(M.Cell(), 150, 14.1) < 0.20
    with pytest.raises(ValueError, match="Bi"):
        M.closed_shift(M.Cell(k=0.3), 150, 14.1)


def test_closed_estimate_of_the_15_mm_prismatic_cell():
    """A slab: the shift is Lambda ln(1 + Bi/3) with Bi = h R/k, R half the thickness; Lambda is that of the 15 mm cell on the page."""
    cell = M.Cell(**M.THICK)
    lam, Bi = 13.93, cell.biot(147.9)
    assert abs(M.closed_shift(cell, 147.9, lam) - lam * M.log1p(Bi / 3)) < 1e-12
    assert 0.20 < M.closed_shift(cell, 147.9, lam) < 0.22          # the resolved cell gives 0.21 K
    with pytest.raises(ValueError, match="Bi"):
        M.closed_shift(M.Cell(W=0.035, R=0.0075, k=0.2), 150, 14.1)


def test_of_radius_refuses_a_size_without_masses():
    """The electrode masses are grams per cell: a radius outside Table II raises an error that names the scaling."""
    with pytest.raises(ValueError, match="scaled with the volume"):
        M.of_radius(1.05)
    assert M.of_radius(1.2).mc == 10.7


def test_short_horizon_is_not_silent():
    """A run that is still heating at the horizon raises."""
    with pytest.raises(RuntimeError, match="horizon"):
        M.uniform(replace(M.Cell(), t_end=600.0), 150)


def test_stored_claim():
    """A stored claim: the critical oven temperature of the uniform cell."""
    assert abs(M.critical(M.Cell()) / load_claims(PAGE)["tc_uniform"] - 1) < 1e-5
