"""Fast checks of model.py for page I2.2 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pymrm.checks import check_jacobian

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_uniform_model_4cm():
    """Eq. 13 with the closed field integral against the independent check rows."""
    points = M.uniform_turning_points(M.Slab(d=0.04))
    for (_, power), tag in zip(points, ("ign", "ext"), strict=True):
        ref, rtol = _check(f"4cm_{tag}_lumped_kW_cm3")
        assert abs(power / ref - 1) <= rtol


def test_field_integral_derivative():
    """The analytic derivative of the field integral against central differences."""
    slab, v, h = M.Slab(d=0.03), np.array([0.5, 3.0, 6.0]), 1e-5
    num = (M.field_integral(slab, v + h)[0] - M.field_integral(slab, v - h)[0]) / (2 * h)
    assert np.allclose(M.field_integral(slab, v)[1], num, rtol=1e-6)


def test_full_model_1cm():
    """One fast solve: both critical powers on 50 and 100 cells, and a stored claim."""
    pair = M.compare(M.Slab(), (50, 100))
    for key, tag, word in (("up", "ign", "upper"), ("lo", "ext", "lower")):
        ref, _ = _check(f"1cm_{tag}_full_kW_cm3")
        assert abs(pair[key].full / ref - 1) < 1e-5
        assert abs(pair[key].excess - load_claims(PAGE)[f"excess_1cm_{word}"]) < 1e-4


def test_critical_powers_refuses_and_warns():
    """Impossible constants and a missing turning point raise; a large Bi_s warns."""
    for bad in (dict(K=-10.0), dict(d=0.0), dict(emissivity=1.2), dict(eps_r=0.5), dict(tan_d=0.0),
                dict(law="linear"), dict(d=0.04, chi=0.5)):
        with pytest.raises(ValueError):
            M.critical_powers(replace(M.Slab(), **bad))
    with pytest.warns(UserWarning, match="above 1"):
        M.critical_powers(M.Slab(d=0.04))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = M.critical_powers(M.Slab())
    assert out["up"]["corrected"] < out["up"]["uniform"]


@pytest.mark.parametrize("chi", [2.0, 3.0])
def test_default_scan_runs_for_steep_absorption(chi):
    """``compare`` and ``full_turning_points`` run with their defaults and agree."""
    slab = M.Slab(chi=chi)
    pair, rows = M.compare(slab), M.full_turning_points(slab)
    assert [r["power"] for r in rows] == [pair["up"].full, pair["lo"].full]
    ref = load_data("check_values_plancheck.csv", page=PAGE).set_index("name").value
    for key, word in (("up", "upper"), ("lo", "lower")):
        assert abs(pair[key].full / ref[f"chi{chi:g}_1cm_{word}_full"] - 1) < 3e-4


def test_held_field_jacobian():
    """Exact Jacobian with the field held, against central differences."""
    m = M.SlabModel(M.Slab(field="held"), 20)
    x = m.start(2.0)
    x = x * (1 + 0.1 * np.sin(np.arange(x.size)))
    assert check_jacobian(lambda y: m.residual(y, mean=2.0), x)["ok"]


def test_short_scan_warns():
    """1 cm, chi = 0.6: the default scan misses the lower power and says so."""
    slab = M.Slab(chi=0.6)
    with pytest.warns(UserWarning, match="odd number"):
        assert len(M.full_turning_points(slab, (50, 100))) == 1
    found = M.full_turning_points(slab, (50, 100), M.scan_means(14.0))
    assert len(found) == 2
    assert abs(found[1]["power"] / 8.252 - 1) < 1e-3       # reader's own solver
