"""Fast checks of model.py for page C2.8 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import (Feed, PlugFlow, Scheme, closed_form_irreversible, march,  # noqa: E402
                   molar_mass, se_deviation)

PAGE = HERE.name
FEED_E = {"C2H6": 100.0 / 3600.0 * molar_mass("C2H6")}   # g/s: 100 mol/h ethane


def _ethane(reverse=True, only_r1=False):
    arr = load_data("sundaram-1977-arrhenius.csv", page=PAGE, dtype=str)
    rows = arr[(arr.part == "I") & (arr.table == "3")]
    if only_r1:
        rows = rows[rows.coefficient == "k1"]
    eq = load_data("sundaram-1977-equilibrium.csv", page=PAGE, dtype=str)
    Kc = {r.reaction: float(r.Kc) for r in eq[(eq.kind == "table") & (eq.T_C == "800")].itertuples()}
    rev = [reverse if c == "k1" else True for c in rows.coefficient]
    return Scheme(rows.reaction, rows.A.astype(float), rows.E.astype(float), rows.dagger == "1",
                  Kc, reverse=rev)


def test_element_balance():
    """Every reaction of ethane model III balances C and H, and so does a solve."""
    sch = _ethane()
    assert np.abs(sch.element_imbalance()).max() == 0.0
    feed = Feed(sch, FEED_E, 0.4, 800.0, 2.0)
    pf = PlugFlow(feed, n=200).solve(1.0)
    F = pf.u[:, :-1] * feed.Ft0
    ref = sch.atoms @ feed.F0
    assert np.abs((F @ sch.atoms.T - ref) / ref).max() < 1e-12


def test_reaction1_closed_form():
    """Reaction 1 alone, irreversible: the pymrm outlet meets the closed form at first order."""
    feed = Feed(_ethane(reverse=False, only_r1=True), FEED_E, 0.4, 800.0, 2.0)
    V = closed_form_irreversible(feed, feed.k[0], 0.6)
    X = [feed.conversion(PlugFlow(feed, n=n).solve(V).outlet()[0], "C2H6") for n in (400, 800)]
    assert abs(X[1] - 0.6) < 1e-3
    assert abs((X[0] - 0.6) / (X[1] - 0.6) - 2.0) < 0.05
    F, _ = march(feed, V)
    assert abs(feed.conversion(F, "C2H6") - 0.6) < 1e-9


def test_second_order_step_of_one_species():
    """A dagger step needs two reactant terms: ``2A`` is refused, ``A + A`` gives k C^2."""
    with pytest.raises(ValueError, match="A \\+ A"):
        Scheme(["2C2H4 -> C4H8"], [5.0], [0.0], [True])
    sch = Scheme(["C2H4 + C2H4 -> C4H8"], [5.0], [0.0], [True])
    C = np.array([[0.3, 0.0]])
    assert abs(sch.rates(C, sch.rate_constants(800.0))[0, 0] - sch.rate_constants(800.0)[0] * 0.3 ** 2) < 1e-15


def test_stored_claim_reproduced():
    """The committed SE deviation of ethane k8 at 800 C, held to its claim's rtol."""
    est = load_data("sundaram-1977-estimates.csv", page=PAGE, dtype=str)
    r = est[(est.table == "2") & (est.model == "III") & (est.coefficient == "k8") & (est.T_C == "800")].iloc[0]
    arr = load_data("sundaram-1977-arrhenius.csv", page=PAGE, dtype=str)
    line = arr[(arr.table == "3") & (arr.part == "I") & (arr.coefficient == "k8")].iloc[0]
    dev = se_deviation(float(line.A), float(line.E), 800.0, r.value, float(r.t))
    x0 = load_claims(PAGE)["R1_eth_k8_800_dev_SE"]
    assert abs(dev - x0) <= 1e-9 * abs(x0)
