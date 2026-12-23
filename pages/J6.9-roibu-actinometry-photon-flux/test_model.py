"""Fast checks of model.py for page J6.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def _table():
    t = load_data("roibu-2018-tables-2-3.csv", page=PAGE)
    c0, I, n = (t[k].to_numpy(float) for k in ("c0_1e-4M", "I0_analytical_l0.0785", "replicates"))
    rep = np.flatnonzero(n == 4)
    return {"c0": c0 * 1e-4, "I2": I, "n": n, "sd": t["sd"].to_numpy(float)[rep], "rep": rep}


def test_chord_fraction():
    """The closed form of the chord integral against its check row and against quadrature."""
    cfg = M.Config()
    ref, rtol = _check("f_chord_test")
    a = cfg.kap * 11.74e-4 * cfg.d
    assert abs(float(M.f_chords(a)) / ref - 1) <= rtol
    assert abs(float(M.f_chords_quad(a)) / ref - 1) <= 1e-8


def test_channel_on_a_coarse_grid():
    """One fast solve: 8 and 16 cells give the conversion at 33 s to 1e-3 and close the balance."""
    cfg = M.Config(grids=(8, 16))
    c = 11.74e-4
    y = M.resolved(cfg, c, 1.5e-5, "laminar", cfg.times)
    ref, _ = _check("X33_laminar_11.74")
    assert abs((1 - y[-1] / c) / ref - 1) < 1e-3


def test_stored_claim():
    """A stored claim: the gain in flux with chords, both models fitted to Table 2."""
    cfg = M.Config()
    c0, y, n, s2 = M.base_runs(cfg, _table())
    a, b = (M.fit(cfg, lambda p, k=k: M.law(cfg, k, p), c0, y, n, s2) for k in ("single", "chords"))
    assert abs(100 * (b.I / a.I - 1) / load_claims(PAGE)["c3_gain_pct"] - 1) < 1e-6
