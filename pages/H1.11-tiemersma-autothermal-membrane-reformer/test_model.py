"""Fast checks of model.py for page H1.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.fixture(scope="module")
def thermo():
    return M.Thermo(load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer"))


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_level(thermo):
    """The adiabatic equilibrium temperature against the independent check rows."""
    for P in (1.013, 3, 10):
        ref, rtol = _check(f"level_{P:g}bar")
        assert abs(M.level(thermo, P) / ref - 1) <= rtol


def test_bed(thermo):
    """One fast solve: the membrane bed on 80 cells, its balances and the hydrogen removed."""
    b = M.Bed(thermo, M.Case(n=80)).solve()
    assert max(b.balances()) < 1e-9
    ref, _ = _check("mem_removed_per_CH4")
    assert abs(b.removed / ref - 1) < 1e-3


def _report(thermo, cracking=lambda T: 0.0, **k):
    return M.level_report(thermo, cracking, **{"P": 1.1, **k})["warnings"]


def test_no_warning_for_the_printed_feed(thermo):
    """The printed feed brings no warning."""
    assert not _report(thermo)


def test_heat_warning(thermo):
    """More oxygen, or more steam at O2/CH4 0.40, warns that the bed can end hotter than the level; the printed feed does not."""
    assert any("brings" in w for w in _report(thermo, o2=0.45, h2o=1.55))
    assert any("brings" in w for w in _report(thermo, o2=0.40, h2o=3.0))
    assert not any("brings" in w for w in _report(thermo, o2=0.30, h2o=1.7))
    assert M.complete_reforming_state(0.1, 0.5) is None  # h2o + 2 o2 < 1: no such state, no heat warning


def test_cold_feed_warning(thermo):
    """A feed colder than 400 C warns that the bed may not light; the feed at 600 C does not."""
    assert any("colder" in w for w in _report(thermo, T_in=623.15))
    assert not any("colder" in w for w in _report(thermo, T_in=873.15))


def test_carbon_warning(thermo):
    """Carbon warns when the graphite activity at the level is above 1, and not below."""
    assert any("carbon" in w for w in _report(thermo, cracking=lambda T: 1e9))
    assert not any("carbon" in w for w in _report(thermo))


def test_stored_claim(thermo):
    """A stored claim: the level of the paper's feed at 10 bar."""
    assert abs(M.level(thermo, 10.0) / load_claims(PAGE)["level_10bar"] - 1) < 1e-9
