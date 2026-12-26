"""Fast checks of model.py for page A3.14 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_march_against_series():
    """One fast solve: 80 cells give the Bessel series to 5e-5 at GZ 4.93."""
    x = np.array([0.0, 0.5, 1.0])
    assert np.abs(M.theta(x, 4.93) - M.theta_series(x, 4.93)).max() < 5e-5


def test_axial_shift():
    """Axial conduction with a lossless inlet shifts the developed mean by 2 eps."""
    mean, _ = M.AxialBed(0.258, 0.2, n_r=10, n_z=60).at_height()
    assert abs(mean - 2 / 0.258 - 0.4) < 1e-4


def test_check_value_and_stored_claim():
    """The crossing of the straight line: the check row and the stored claim."""
    points = M.panels(load_data("martin-nilles-1993-abb9-10-points.csv", page=PAGE, dtype={"panel": str}))
    star = 2 / M.rms_h(points["9b"][0])
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    assert abs(star / float(cv.loc["BID_star_9b", "value"]) - 1) < 1e-9
    assert abs(star / load_claims(PAGE)["c5_star"] - 1) < 1e-9


def test_wall_temperature_error_two_routes():
    """A wall temperature read once with one sensor's noise: closed form against the covariance matrix."""
    points = M.panels(load_data("martin-nilles-1993-abb9-10-points.csv", page=PAGE, dtype={"panel": str}))
    x = points["9b"][0]
    cov = M.one_root(lambda BD: M.tw_ratio_cov(x, BD, 1.0) - 1, 0.1, 400.0)
    assert abs(cov / M.tw_star(x, 1.0) - 1) < 1e-6
    assert abs(M.tw_star(x, 0.0) / (2 / M.rms_h(x)) - 1) < 1e-12


def test_alpha_w_error_without_solution():
    """At constant flux a conductivity too low by more than the wall share allows has no solution."""
    import pytest
    with pytest.raises(ValueError):
        M.alpha_w_error(40.0, -0.15)
    assert M.alpha_w_error(32.9, -0.09) > 0


def test_alpha_w_error_small_error_at_constant_temperature():
    """The error of the wall coefficient is -(1 - s)/s times a small error of the conductivity, s = d ln nu / d ln BI_D."""
    B, h, e = M.bi_d0(10.0), 1e-4, 1e-4
    s = np.log(M.nu_developed_T(B * (1 + h)) / M.nu_developed_T(B * (1 - h))) / np.log((1 + h) / (1 - h))
    assert abs(M.alpha_w_error(10.0, e, wall="temperature") / e / (-(1 - s) / s) - 1) < 1e-3


def test_eq11_constant_is_one_place():
    """With b0 = 2.0 in the configuration the wall-share and overall-coefficient studies follow a root of their own."""
    from dataclasses import replace
    from scipy.optimize import brentq
    cfg = replace(M.C0, b0=2.0)
    share = brentq(lambda Dd: M.NU_Q / (M.NU_Q + cfg.b0 * Dd + cfg.b1) - 0.1, 1.0, 200.0)
    assert abs(M.study_share(cfg, {})["c6_Dd_10pct"] / share - 1) < 1e-12
    flip = brentq(lambda Dd: M.nu_developed_T(cfg.b0 * Dd + cfg.b1) / (1 + cfg.e_minus) - cfg.nu_T, 1.0, 200.0)
    assert abs(M.study_overall(cfg, {})["c8_Dd_flip"] / flip - 1) < 1e-6
    assert abs(M.bi_d(0.0, 10.0, 20.0, cfg=cfg) / M.bi_d0(10.0, cfg) - 1) < 1e-12


def test_line_misread_developed_and_scope():
    """A developed profile is read exactly as a line; at GZ 10 the conductivity reads high and the wall coefficient low."""
    x = np.linspace(0.05, 0.95, 9)
    Lr, aw, _ = M.line_misread(x, 0.2, 8.1)
    assert abs(Lr) < 1e-6 and abs(aw) < 1e-6
    Lr, aw, r2 = M.line_misread(x, 10.0, 8.1)
    assert Lr > 0.1 and aw < -0.02 and r2 > 0.98
