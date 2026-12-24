"""Fast checks of model.py for page J6.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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
    return M.Thermo.nasa(load_data("nasa-tm4513-gas.csv", page=PAGE))


def _check(name):
    table = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(table.loc[name, "value"]), float(table.loc[name, "rtol"])


def test_state_and_ceiling(thermo):
    """The test condition (3000 K, 1 atm) and the ceiling against the independent check rows."""
    gas = M.Gas(thermo)
    for value, name in ((gas.state(3000.0).X, "eq_3000_X"), (gas.state(3000.0).eta, "eq_3000_eff"), (gas.best().eta, "best_eff")):
        ref, rtol = _check(name)
        assert abs(float(value) / ref - 1) <= rtol


def test_window_is_consistent_with_the_line(thermo):
    """At both ends of the window the hot share has the efficiency asked for (0.3 atm)."""
    gas = M.Gas(thermo, 0.3 * M.P_ATM)
    for share in gas.window(0.03, 0.42):
        assert abs(float(gas.at_x(0.03 / share).eta) - 0.42) < 1e-8


@pytest.mark.parametrize("X, eta", [(0.10, 0.60), (0.90, 0.46), (0.10, 45.0), (10.0, 0.3), (0.10, -0.1)])
def test_window_raises(thermo, X, eta):
    """Points that no heated share reaches, and percentages given for fractions."""
    with pytest.raises(ValueError):
        M.Gas(thermo).window(X, eta)


def test_pressure_range(thermo):
    """The reuse functions refuse pressures they were not tried at."""
    with pytest.raises(ValueError, match="atm"):
        M.Gas(thermo, 20 * M.P_ATM).ceiling(0.1)


def test_spreading_against_series(thermo):
    """One fast pymrm run on 50 rings against the Bessel series, another share and core."""
    gas = M.Gas(thermo)
    eta = M.HotCore(gas, 0.4, 50, ratio=0.9).march(5, (0.01, 0.1))[0]
    route = M.BesselRoute(gas, 0.4)
    assert abs(eta[0] / route.read(0.01, 0.9)[0] - 1) < 3e-3
    assert abs(eta[1] / route.read(0.1, 0.9)[0] - 1) < 3e-3


def test_share_is_a_fraction(thermo):
    """A share in per cent and an odd number of rings are refused."""
    for share, n in ((20, 50), (1.0, 50), (0.2, 51)):
        with pytest.raises(ValueError, match="fraction"):
            M.HotCore(M.Gas(thermo), share, n)


def test_stored_claim(thermo):
    """A stored claim: temperature of the hot share in the opening's example."""
    assert abs(float(M.Gas(thermo).at_x(0.5).T) / load_claims(PAGE)["c6_T"] - 1) < 1e-6
