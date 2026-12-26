"""Fast checks of model.py for page B3.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _agrees(name, value):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return abs(value / float(cv.loc[name, "value"]) - 1) <= float(cv.loc[name, "rtol"])


def test_loss_along_a_history():
    """Eq. 6 and the consecutive scheme at the test condition against the check rows."""
    T = M.temperature(M.GRID.nodes, 1510.0, 0.0258)
    for kind in ("compete", "consec"):
        assert _agrees(f"W_{kind}_1510K_100ms", M.LOSS[kind](T, M.GRID.h, M.PRINTED)[1000])


def test_ramp():
    """A linear ramp to 2100 K by the exponential integral."""
    assert _agrees("ramp_yield_1e+05_2100K", M.ramp_yield(1e5, 2100.0, M.PRINTED))


def test_sphere():
    """One fast solve: 10 cells against the exact series."""
    y = M.SphereModel(2100, 2.95e-3, 10.0, n=10).solve(200)["yield"]
    assert abs(y - M.sphere_series(2100, 2.95e-3, 10.0)) < 4e-4


def test_stored_claim():
    """One stored claim: the size at which the yield falls by 0.01."""
    size = M.study_size(M.Config(), None)["c17_size_um"]
    assert abs(size / load_claims(PAGE)["c17_size_um"] - 1) < 1e-4


def test_symbols_beyond_the_grid_or_of_an_unknown_coal(monkeypatch):
    """Both limits of ``Symbols`` raise an error that names what to set."""
    fig = M.Fig6(*(load_data(f"kobayashi1977-fig6-{n}.csv", page=PAGE) for n in ("curves", "points")))
    monkeypatch.setattr(M, "history_temperatures", lambda fig, name: {k: M.GRID.nodes for k in fig.keys})
    M.Symbols(fig)
    with pytest.raises(ValueError, match="COALS"):
        M.Symbols(fig, coals=("peat",))
    monkeypatch.setattr(M, "GRID", M.TimeGrid(0.1, 1000))
    with pytest.raises(ValueError, match="GRID"):
        M.Symbols(fig)


def test_two_runs_under_one_label_raise():
    """Two series listed one after another under one (coal, furnace_K) label raise an error."""
    curves, points = (load_data(f"kobayashi1977-fig6-{n}.csv", page=PAGE) for n in ("curves", "points"))
    fig = M.Fig6(curves, points)
    d = curves[curves.furnace_K == 1510]
    with pytest.raises(ValueError, match="furnace_K"):
        M.Fig6(pd.concat([d, d]), points)
    assert fig.keys


def test_symbols_for_three_coals(monkeypatch):
    """With three coal names the default ``lower`` of two entries still works for the coal in third position."""
    fig = M.Fig6(*(load_data(f"kobayashi1977-fig6-{n}.csv", page=PAGE) for n in ("curves", "points")))
    monkeypatch.setattr(M, "history_temperatures", lambda fig, name: {k: M.GRID.nodes for k in fig.keys})
    monkeypatch.setattr(M, "COALS", ("peat", "lignite", "bituminous"))
    assert {k[0] for k in M.Symbols(fig, coals=("bituminous",)).keys} == {"bituminous"}
    assert len(M.Symbols(fig, coals=M.COALS, lower=(0.0, 0.0)).keys) == len(M.Symbols(fig, coals=("lignite", "bituminous")).keys)
