"""Fast checks of model.py for page C1.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.fixture(scope="module")
def mech():
    return M.Mechanism(load_data("grabow-2011-steps.csv", page=PAGE), load_data("grabow-2011-si-species.csv", page=PAGE))


@pytest.fixture(scope="module")
def best(mech):
    return M.table_s2_energies(mech, load_data("rangarajan-2017-table-s2.csv", page=PAGE), "set_259")


def test_best_set_against_check_rows(mech, best):
    """Methanol, water and route share of set 259 at the industrial condition; the stored claim."""
    s = M.Reactors(mech, **M.INDUSTRIAL).solve(best)
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    for name, x in (("M", s.methanol[0]), ("W", s.water[0]), ("share", s.route[0])):
        row = cv.loc[f"S17_259_ind_{name}"]
        assert abs(x / row.value - 1) <= row.rtol
    assert abs(100 * s.route[0] / load_claims(PAGE)["t_259_route"] - 1) < 1e-3


def test_sensitivity_against_differences(mech, best):
    """The derivative used by the refit, against central differences along one direction."""
    r = M.Reactors(mech, **M.TEST)
    u, v = M.as_vector(mech, best), np.random.default_rng(1).standard_normal(63)
    s = r.solve(best)
    made = r.sensitivity(s, M._d_net(mech, s, best))[1][0, list(M.GAS).index("CH3OH")] @ v
    a, b = (r.solve(M.from_vector(mech, u + h * v)).methanol[0] for h in (1e-4, -1e-4))
    assert abs((a - b) / 2e-4 / made - 1) < 1e-4


def test_shares_at(mech, best):
    """The function for reuse agrees with `Reactors`, warns outside the runs and refuses wrong input."""
    y = {"CO": 0.10, "CO2": 0.05, "H2": 0.85}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = M.shares_at(mech, best, y, 505.0, 40.0, 0.5)
    assert abs(sum(out["coverage"].values()) - 1) < 1e-9
    assert abs(out["net_co2"] - out["water"] / out["methanol"]) < 1e-3
    with pytest.warns(UserWarning, match="extrapolation"):
        M.shares_at(mech, best, y, 528.0, 76.0, 5.0)
    for q in (0.01, 3.0):                                            # flow outside that of the 108 conditions
        with pytest.warns(UserWarning, match="extrapolation"):
            M.shares_at(mech, best, y, 505.0, 40.0, q)
    with pytest.raises(ValueError, match="neither CO2 nor water"):
        M.shares_at(mech, best, {"CO": 0.1, "H2": 0.9}, 505.0, 40.0, 0.5)
    for bad in (dict(y_in={"CO": 0.2, "H2": 0.7}), dict(y_in={"CO": -0.1, "CO2": 0.2, "H2": 0.9}), dict(y_in={"H2": 1.0}),
                dict(T=540.0), dict(T=480.0), dict(P=0.0), dict(q=-1.0)):
        with pytest.raises(ValueError):
            M.shares_at(mech, best, **(dict(y_in=y, T=505.0, P=40.0, q=0.5) | bad))


def test_rise_limits():
    """Straight lines between points; a curve that does not pass the limit twice is refused."""
    assert M.rise_limits([0, 1, 2], [4, 0, 2], 1.0) == (0.75, 1.5)
    with pytest.raises(ValueError):
        M.rise_limits([0, 1, 2], [4, 0, 0.5], 1.0)


def test_refit_refuses_a_percentage(mech, best):
    """A share of 60 (per cent) in place of 0.60 is an error, not a search that runs on."""
    with pytest.raises(ValueError, match="fraction"):
        M.refit(mech, best, (np.zeros(63), np.ones(63)), M.INDUSTRIAL, M.INDUSTRIAL, 60.0)


def test_label_is_what_labelled_co2_measures(mech, best):
    """Label in with the feed equals label out; CO2 made from CO is not labelled; both counts of the route."""
    s = M.Reactors(mech, **M.stack(M.INDUSTRIAL, M.TEST)).solve(best)
    assert np.abs(s.label_balance_gap()).max() < 1e-5
    assert np.abs(s.label_balance_gap(("CO2*",))).max() > 1e-2
    assert abs(s.label[0] - 0.7033) < 1e-3 and abs(s.label_of_adsorbed_co2[0] - 0.7138) < 1e-3
    assert abs(s.route_ch3o2[0] - s.route[0]) < 0.01
