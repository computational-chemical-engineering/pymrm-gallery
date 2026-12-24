"""Fast checks of model.py for page A2.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _tables():
    return {"tables": load_data("bezzo-macchietto-2004-tables-1-2.csv", page=PAGE, dtype=str)}


def test_table_1_against_its_definitions():
    """Seven of nine entries below the floor; the weakest ratio is the stored claim."""
    B = M.tables(M.C0, _tables())
    assert B["t1_count"] == 7 and B["t2_count"] == 3
    assert abs(B["t1_weakest"] / load_claims(PAGE)["t1_weakest"] - 1) < 1e-9


def test_floor_holds_for_two_fields():
    """The floor is a lower bound of the rms difference, reached by a shifted and scaled field."""
    x = np.random.default_rng(0).uniform(size=400)
    y = np.random.default_rng(1).uniform(size=400)
    assert M.rms(x - y) >= M.error_floor(x.mean(), x.std(), y.mean(), y.std())
    z = 0.4 * x + 0.1
    assert abs(M.rms(x - z) - M.error_floor(x.mean(), x.std(), z.mean(), z.std())) < 1e-14


def test_block_model():
    """The 5 x 5 zone model against the independent network rows."""
    sol = M.solve_zones(M.blocks(5), M.C0.strength)
    for t in (100, 200, 300):
        ref, rtol = _check(f"Z_std_5x5_t{t}")
        assert abs(sol[float(t)].std() / ref - 1) <= rtol


def test_tracer_on_a_coarse_grid():
    """n = 50: mean and standard deviation within the second-order error of the reference."""
    f = M.field(50, M.C0.strength, M.C0.dispersion, True)
    assert abs(f[100.0].mean() - _check("X_mean_t100")[0]) < 1e-4
    assert abs(f[100.0].std() - _check("X_std_t100")[0]) < 1e-3


def test_zone_exchange_conserves_and_is_symmetric():
    """Dispersion between zones moves tracer, loses none, and is symmetric in the zone areas."""
    z = M.blocks(5)
    E = M.zone_exchange(z, M.C0.dispersion)
    area = np.bincount(z) * (M.LENGTH / M.M)**2
    assert abs(area @ E).max() < 1e-12
    W = E * area[:, None]
    assert abs(W - W.T).max() < 1e-12 and E[0, 1] > 0


def test_reversed_flow_is_refused(monkeypatch):
    """A stream function with the sign reversed (inflow through the outlet port) raises."""
    import pytest
    stream = M.stream
    monkeypatch.setattr(M, "stream", lambda x, y, s: -stream(x, y, s))
    with pytest.raises(ValueError, match="inflow through the left wall"):
        M.face_velocities(10, M.C0.strength)
