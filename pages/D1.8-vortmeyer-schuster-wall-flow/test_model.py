"""Fast checks of model.py for page D1.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    row = load_data("check_values.csv", page=PAGE).set_index("name").loc[name]
    return float(row["value"]), float(row["rtol"])


@pytest.mark.parametrize("re", [4, 77, 103, 532])
def test_closed_formula(re):
    """Coefficient n and share within d_p/2, and the maximum at a quarter of a diameter."""
    f = M.ClosedFormula(re, 9.3)
    for name, x in (("n", f.n), ("share", f.share())):
        ref, rtol = _check(f"formula_{name}_Re{re}")
        assert abs(x / ref - 1) <= rtol
    assert f.u(0.25) > max(f.u(0.249), f.u(0.251))


def test_equation_against_check_values():
    """Averaged voidage at Re_p 532: share, near-wall maximum and pressure gradient."""
    flows = {n: M.WallFlow(9.3, M.averaged(0.33), n) for n in (400, 800)}

    def at(n):
        p = flows[n].solve(532)
        return p.share(), p.peak()[1], p.G
    for name, x in zip(("share", "max", "G"), M.richardson(at)):
        ref, rtol = _check(f"V_{name}_Re532")
        assert abs(x / ref - 1) <= rtol


def test_empty_tube():
    """Poiseuille flow: G = 8/a**2 and a parabola."""
    p = M.WallFlow(9.3, M.Voidage(lambda z: 1 + 0 * z), 400).solve(0.0)
    assert abs(p.G / M.empty_tube_G(9.3) - 1) < 1e-4
    assert abs(p.u(1.0) - 2 * (1 - (3.65 / 4.65)**2)) < 1e-4


def test_marker_share_plug_flow():
    """Plug flow gives the area share of the outer zone; the no-slip point lowers it."""
    area = 1 - ((4.65 - 0.5) / 4.65)**2
    assert abs(M.marker_share([0.1, 0.4], [1.0, 1.0], 4.65, wall_point=False) - area) < 1e-14
    assert M.marker_share([0.1, 0.4], [1.0, 1.0], 4.65) < area


def test_stored_claim():
    """A stored claim: the largest share of the closed formula in the four runs."""
    top = max(M.ClosedFormula(re, 9.3).share() for re in (4, 77, 103, 532))
    assert abs(top / load_claims(PAGE)["share_formula_max"] - 1) < 1e-9
