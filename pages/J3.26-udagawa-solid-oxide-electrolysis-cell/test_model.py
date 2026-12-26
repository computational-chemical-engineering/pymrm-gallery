"""Fast checks of model.py for page J3.26 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
TH = M.Thermo.from_shomate(load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer"))


def _check(name):
    row = load_data("check_values.csv", page=PAGE).set_index("name").loc[name]
    return float(row["value"]), float(row["rtol"])


@pytest.mark.parametrize("tag, change", [("paper", {}), ("closed_aged", dict(balance="closed", **M.HALVED))])
def test_insulated_cell_against_solve_bvp(tag, change):
    """Extrapolated voltage and outlet temperature against the independent check rows."""
    run, cfg = M.Runner(TH), replace(M.BASE, **change)
    a, b = run.stack(cfg, 100), run.stack(cfg, 200)
    for name, x in (("U", M.richardson(a.U, b.U)), ("dT", M.richardson(a.dT, b.dT))):
        ref, rtol = _check(f"{tag}_{name}")
        assert abs(float(x) / ref - 1) <= rtol


def test_held_cell_against_quadrature():
    """The held cell on a grid and by the grid-free quadrature."""
    run = M.Runner(TH)
    u = float(M.richardson(run.twin(M.BASE, 100).U, run.twin(M.BASE, 200).U))
    assert abs(u - M.isothermal_voltage(TH, M.BASE)) < 1e-6


def test_wrong_input_raises():
    """Steam use outside (0, 1), two operating variables, air with the printed balance, a voltage out of reach."""
    run = M.Runner(TH)
    for kw in (dict(current=5000.0, use=1.2), dict(current=5000.0, voltage=1.3), dict(voltage=1.6), dict(current=5000.0, air=1.0, balance="paper")):
        with pytest.raises(ValueError):
            M.stack_and_twin(run, **kw)
    with pytest.warns(UserWarning, match="outside the window"):
        M.stack_and_twin(run, current=1000.0)


def test_stored_claim():
    """A stored claim: the size of the hand rule at the base case."""
    beta = M.isothermal_voltage(TH, M.BASE, 1023.5) - M.isothermal_voltage(TH, M.BASE, 1022.5)
    assert abs(M.rule(beta, M.kappa(TH)) / load_claims(PAGE)["c9_rule"] - 1) < 1e-6


@pytest.mark.parametrize("name, value", [("use", 0.6), ("T_in", 1000.0), ("h_loss", 5.0)])
def test_reuse_takes_the_operation_of_the_cell(name, value):
    """A configuration that carries the operation gives what the same value given as an argument gives, for both functions."""
    run, cell = M.Runner(TH), replace(M.BASE, **{name: value})
    a = M.stack_and_twin(run, cell, current=5000.0, n=40)
    b = M.stack_and_twin(run, M.BASE, current=5000.0, n=40, **{name: value})
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-12)
    assert M.hand_rule(run, cell)["M"] == pytest.approx(M.hand_rule(run, M.BASE, **{name: value})["M"], rel=1e-12)


def test_reuse_voltage_search_starts_from_the_cell_current():
    """A voltage search of a cell that carries its own current searches around that current."""
    run = M.Runner(TH)
    cell = replace(M.BASE, j_mean=3000.0, use=0.6)
    u = M.stack_and_twin(run, cell, current=3000.0, n=40)["stack"]["voltage_V"]
    j = M.stack_and_twin(run, cell, voltage=u, n=40)["stack"]["current_A_m2"]
    assert j == pytest.approx(3000.0, rel=2e-3)
