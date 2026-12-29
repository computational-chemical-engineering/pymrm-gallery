"""Fast checks of model.py for page J1.15 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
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


def test_isotherms():
    """Hot loadings of the four laws against the independent check rows."""
    for law, tag in ((M.PAPER, "paper"), (M.DEVELOPERS, "developers"), (M.RIVAL_A, "rivalA"), (M.RIVAL_B, "rivalB")):
        ref, rtol = _check(f"{tag}_368K_200Pa_RH0.06")
        assert abs(law(368.15, 200.0, M.gab(0.06)) / ref - 1) <= rtol


def test_cycle_against_stored_run():
    """One steady cycle on 5 cells gives the stored production and closes the CO2 balance."""
    t = load_data("orders.csv", page=PAGE)
    t = t[(t.law == "developers") & (t.cells == 5) & (t.downwind_share == 0)].sort_values("steam_mol_s")
    cases = [M.Case(M.DEVELOPERS, k_hot=2e-3, steam=f, t4=8000.0) for f in t.steam_mol_s]
    r = M.Bed(cases, 5).steady()[1]
    assert np.allclose(r["production"], t.production_kg_h, rtol=2e-4)
    assert np.abs(r["balance"]).max() < 1e-5


def test_dry_bed_without_heating():
    """A bed whose wall stays at the start temperature stays there when nothing adsorbs."""
    wall = (np.array([0.0, 600.0]), np.full(2, M.T_START + 273.15))
    _, T, _ = M.DryBed([(None, 0.0, 0.0)], wall, n=4).solve(t_end=300.0, dt=60.0)
    assert np.abs(T - T[0]).max() < 1e-8


def test_reuse_functions_refuse_bad_input():
    """Negative loadings and impossible amounts stop with an error."""
    with pytest.raises(ValueError, match="negative"):
        M.steam_gain(lambda T, p, w: 1.4 - 0.004 * T + 0 * p, 1e-3)
    with pytest.raises(ValueError, match="falls"):
        M.check_law(lambda T, p, w: 1.0 / (1 + p))
    with pytest.raises(ValueError, match="rises with temperature"):
        M.check_law(lambda T, p, w: 1.0 * p / (1 + p) * T / 300.0)
    with pytest.raises(ValueError, match="less CO2"):
        M.steam_test_extra(1.0, 0.1, 0.2)
    assert M.steam_test_extra(2.0, 0.5, 0.1) == pytest.approx(0.2)


def test_default_steam_follows_the_bed(monkeypatch):
    """Without ``steam`` the flow is the paper's smallest one scaled with the mass of the bed."""
    seen = []
    monkeypatch.setattr(M, "best_time", lambda cases, n, **kw: seen.append([c.steam for c in cases]) or
                        [dict(production=1.0, heat=1.0, heat_no_wall=1.0, t4=1.0)] * len(cases))
    long = replace(M.Case(), L=0.02)
    M.steam_gain(lambda T, p, w: 2.0 * p / (1 + p) * np.exp(-(T - 293.0) / 100.0), 1e-3, case=long)
    assert seen[0][1] == pytest.approx(0.2 * M.STEAM_FULL * long.mass / M.Case().mass)


def test_stored_claim():
    """A stored claim: the capacity of the paper's isotherm at the feed."""
    w = M.gab(1150.0 / M.p_sat(293.15))
    assert abs(replace(M.PAPER)(293.15, 40.0, w) / load_claims(PAGE)["c1_capacity"] - 1) < 1e-9
