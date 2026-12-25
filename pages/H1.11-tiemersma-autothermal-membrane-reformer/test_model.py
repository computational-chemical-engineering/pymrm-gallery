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


def test_report_warns(thermo):
    """The reuse function warns for much oxygen and for a cold feed, and not for the paper's feed."""
    assert not M.level_report(thermo, lambda T: 0.0, 1.013)["warnings"]
    assert len(M.level_report(thermo, lambda T: 0.0, 1.1, o2=0.45, T_in=623.15)["warnings"]) == 2


def test_stored_claim(thermo):
    """A stored claim: the level of the paper's feed at 10 bar."""
    assert abs(M.level(thermo, 10.0) / load_claims(PAGE)["level_10bar"] - 1) < 1e-9
