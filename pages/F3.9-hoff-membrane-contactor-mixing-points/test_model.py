"""Fast checks of model.py for page F3.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.fixture(scope="module")
def props():
    """Printed constants of 30 wt% MEA at 40 C."""
    return M.Properties(M.Constants(), load_data("hoff-2003-thesis-viscosity.csv", page=PAGE),
                        load_data("hoff-2004-fig3-mea-40C.csv", page=PAGE))


def _check(name):
    return float(load_data("check_values.csv", page=PAGE).set_index("name").value[name])


def test_properties_and_series(props):
    """Correlations and the eigenfunction series against the independent check rows."""
    assert props.d_cb(0.2) == pytest.approx(_check("prop_D_cb_02"), rel=1e-6)
    assert props.henry(0.4) == pytest.approx(_check("prop_H_04"), rel=1e-6)
    assert M.ConstantWall().gain(0.008) == pytest.approx(_check("graetz_gain3_0.008"), rel=1e-6)


def test_mixing_points_against_raised_diffusivity(props):
    """One fast solve of the two-field tube: the rule and the stored gain at 5 kPa."""
    q = M.rule_table(props, 5e3, 0.2, M.V_LOW, points=(3,), grid=M.Grid(cells=32, steps=20))
    assert q["gain"][0, 0] == pytest.approx(load_claims(PAGE)["gain3_5kPa"], rel=2e-3)
    assert abs(q["gain"][0, 0] - q["raised"][0, 0]) < 0.03


def test_reuse_function_refuses_wrong_inputs(props):
    """Wrong side of the range: an error; a long thin tube: a warning."""
    kw = dict(radius=1.5e-3, length=0.43, velocity=M.V_LOW, diffusivity=5e-10, amine=props.c.amine,
              wall_law=props.wall_law(5e3), y0=0.2, points=3, grid=M.Grid(cells=16, steps=10))
    for bad in (dict(velocity=-0.01), dict(points=0), dict(y0=0.6), dict(y0=0.45, wall_law=props.wall_law(100.0))):
        with pytest.raises(ValueError):
            M.mixing_gain(**{**kw, **bad})
    with pytest.warns(UserWarning, match="saturated wall"):
        M.mixing_gain(**{**kw, "radius": 0.5e-3})


def test_warning_follows_the_number_of_points(props):
    """At X = 0.024 the raised diffusivity promises under 0.02 too much for three points and over it for nine."""
    kw = dict(radius=1.5e-3, length=0.43, velocity=M.V_LOW, diffusivity=1.05e-9, amine=props.c.amine,
              wall_law=props.wall_law(5e3), y0=0.2, grid=M.Grid(cells=16, steps=10))
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        M.mixing_gain(**kw, points=3)
    assert not [w for w in told if "saturated wall" in str(w.message)]
    with pytest.warns(UserWarning, match="9 points"):
        M.mixing_gain(**kw, points=9)


def test_stored_claim(props):
    """A stored claim: the gap at a saturated wall for this tube."""
    assert M.wall_claims(props)["gap_wall_module"] == pytest.approx(load_claims(PAGE)["gap_wall_module"], rel=1e-3)
