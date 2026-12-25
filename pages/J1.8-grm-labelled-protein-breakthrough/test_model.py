"""Fast checks of model.py for page J1.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from pymrm import NumJac  # noqa: E402
from pymrm.checks import check_jacobian  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_ideal_column_and_stored_claim():
    """The jump conditions against the independent row, and one stored claim."""
    i = M.ideal_column(M.TABLE1)
    ref, rtol = _check("ideal_ratio")
    assert abs(i["ratio"] / ref - 1) <= rtol
    assert abs(i["plateau"] / load_claims(PAGE)["ideal_plateau"] - 1) < 1e-8


def test_ideal_column_refuses_and_warns():
    """No band for a label that binds more; a warning when it runs ahead by itself."""
    with pytest.raises(ValueError, match="no band"):
        M.ideal_column(M.TABLE1.label_weaker(0.9))
    with pytest.warns(UserWarning, match="ahead by itself"):
        assert M.ideal_column(M.TABLE1.label_weaker(30))["ratio"] < 0.75


def test_jacobian_and_bead_elimination():
    """The Jacobian against differences, and the Schur solve against one full solve."""
    col = M.Column(M.TABLE1, 8, 5)
    state, _, _ = col.march(col.start(), ((25.0, 500.0),))
    y = state["y"] * (1 + 0.05 * np.sin(np.arange(state["y"].size)))
    zero = np.zeros_like(y)
    args = (0.05, zero[:col.nb], zero[col.nb:], np.ones((1, 3)))

    def fun(x):
        g, blocks = col.residual(x, *args)
        return g, col.full_jacobian(blocks)
    col.numjac = NumJac(col.sp, eps_jac=1e-8)  # the default step 1e-6 leaves 7e-4 here
    assert check_jacobian(fun, y)["max_rel_error"] < 1e-4
    g, blocks = col.residual(y, *args)
    x = col.solve_linear(blocks, g)
    assert np.max(np.abs(col.full_jacobian(blocks) @ x - g)) < 1e-8 * np.max(np.abs(g))


def test_coarse_column():
    """A coarse Table 1 run gives the ratio within 1 %; a longer column equals smaller resistances."""
    r = M.breakthrough(M.TABLE1, 20, 10, ((100.0, 5000.0),))[0]
    assert abs(r["t50_ratio"] / _check("t50_ratio")[0] - 1) < 1e-2
    small = M.breakthrough(M.TABLE1.resistances(4), 20, 8, ((100.0, 3000.0),))[0]
    long = M.breakthrough(replace(M.TABLE1, length=4 * M.TABLE1.length), 20, 8, ((400.0, 12000.0),))[0]
    assert abs(long["t50_ratio"] / small["t50_ratio"] - 1) < 1e-6


def test_default_plan_warns_when_too_coarse():
    """A column of an eighth of the length is too fast for the default step and feed: the readings are wrong, so it warns."""
    with pytest.warns(UserWarning, match="give a plan"):
        M.breakthrough(M.TABLE1.resistances(1 / 8), 20, 8)


def test_feed_without_label_names_the_feed():
    with pytest.raises(ValueError, match="feed"):
        replace(M.TABLE1, feed=(0.143, 0.0))


def test_other_isotherm_is_seen_by_ideal_column(monkeypatch):
    """A Langmuir isotherm in `sorbed` and `content`: the label binds the empty bed less than the native protein at its feed, so the ideal column must warn."""
    b = 0.4286 / (sum(M.TABLE1.feed))
    slopes = np.array([200.0, 80.0])

    def sorbed(c, cfg, iterations=60):
        c = np.asarray(c, float)
        return slopes * c[..., 1:] / (1 + b * (c[..., 1] + c[..., 2]))[..., None]

    def content(c, cfg):
        q = sorbed(c, cfg)
        q0 = cfg.capacity - cfg.nu[0] * q[..., 0] - cfg.nu[1] * q[..., 1]
        return cfg.eps_p * c + (1 - cfg.eps_p) * np.stack([q0, q[..., 0], q[..., 1]], axis=-1)
    monkeypatch.setattr(M, "sorbed", sorbed)
    monkeypatch.setattr(M, "content", content)
    e = M.equilibrium(M.TABLE1)
    assert e["K_clean"][1] < e["K"][0]
    with pytest.warns(UserWarning, match="ahead by itself"):
        M.ideal_column(M.TABLE1)
