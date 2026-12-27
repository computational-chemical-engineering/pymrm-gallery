"""Fast checks of model.py for page I1.17 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_front_theory_against_check_rows():
    """Plateau of the unmixed bed by hand, printed heat."""
    ref, rtol = _check("plateau_unmixed_P")
    assert abs(M.front_theory(M.make("P", "measured"))["plateau"] / ref - 1) <= rtol


def test_one_half_cycle():
    """40 cells: the heat balance of one fuel period closes and the bed stops at the methane limit."""
    c = M.make("F", "measured")
    b = M.Beds([c], 40)
    u = M.warm(900.0, 1.0, 40)[None]
    r = b.half_cycle(u, False, M._clocks([c], 2.0)[0])
    assert abs(b.signal(r["u"])[0]) < 1e-3
    burnt = c.flows[2] * (r["t"][0] - r["unreacted"][0])
    used = c.a0 * c.L * (1 - r["u"][0, :, 2].mean()) / 4
    assert abs(used / burnt - 1) < 1e-6


def test_wrong_inputs_stop():
    """Units and signs."""
    c = M.make("P", "measured")
    for wrong in (dict(P=3.0), dict(G_air=-1.0), dict(w_CuO=20.0), dict(T_stop=800.0), dict(w_CuO=0.05)):
        with pytest.raises(ValueError):
            M.heat_budget(replace(c, **wrong))


def test_stored_claim():
    """The rise of a fully reduced bed with the printed heat, as the page stores it."""
    rise = M.front_theory(M.make("P", "measured"), T0=873.0)["rise_ox"]
    assert abs(rise / load_claims(PAGE)["printed_rise"] - 1) < 1e-9


def test_solver_errors_ask_for_more_cells(monkeypatch):
    """A singular matrix or a failed Newton solve becomes an error that names the remedy; others pass through."""
    c = M.make("P", "measured")

    def stops(*a, **k):
        raise RuntimeError("Did not converge")

    monkeypatch.setattr(M, "run_cycles", stops)
    with pytest.raises(RuntimeError, match="larger n"):
        M.heat_budget(c)

    def other(*a, **k):
        raise RuntimeError("something else")

    monkeypatch.setattr(M, "run_cycles", other)
    with pytest.raises(RuntimeError, match="something else"):
        M.heat_budget(c)
