"""Fast checks of model.py for page J1.22 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    table = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(table.loc[name, "value"]), float(table.loc[name, "rtol"])


def test_closed_form_against_check_rows():
    """Eqs. 12-15, Eq. 9 and Eq. 4 at the conditions of Part I Fig. 7a."""
    cfg = M.Config(CF=2.1, L=5.5).at_flow(0.2)
    for name, got in (("eta_X10_r0", M.eta(0.1, 0.0)),
                      ("n_cp_onset_X10_r0", M.n_cp_onset(0.1, 0.0)),
                      ("tau10_n1_r0", M.tau1_exact(0.1, 1.0, 0.0)),
                      ("n_pore_7a", M.n_pore(cfg)),
                      ("kf_eq4_7a", M.film_coefficient(cfg)),
                      ("dbc_sc_7a", M.dbc_closed_form(cfg)),
                      ("eq9_over_exact_n5", M.eq9_bracket(5.0) / M.tau1_exact(0.1, 5.0, 0.0))):
        ref, rtol = _check(name)
        assert abs(float(got) / ref - 1) <= rtol, name


def test_one_fast_column_solve():
    """One coarse two-site column: the DBC is within a few per cent of the n_z = 60 row."""
    out = M.breakthrough(M.Config(), n_z=20, n_r=8, two_site=True)
    ref, _ = _check("dbc_hb_Lu1min_nz60")
    assert abs(out["dbc"] / ref - 1) < 0.05
    assert abs(out["mass_balance"]) < 1e-3


def test_particle_reaches_eq14():
    """With the pore liquid removed, the particle matches Part I Eq. 14 to better than 1 %."""
    cfg = M.Particle.__init__ and M.Config(K=7.2e5, hold=False)
    ys = np.array([0.3, 0.7])
    err = np.max(np.abs(M.Particle(cfg, 24).uptake(M.theta_eq14(ys, M.r_ratio(cfg))) - ys))
    assert err < 1e-2


def test_second_route_reproduces_the_closed_form():
    """The nu-theta integration of the shrinking-core column, with no closed form in it."""
    ref, rtol = _check("sc_pde_X_at_theta10_n1_r0p1")
    got = M.shrinking_core_pde(1.0, 0.1, M.tau1_exact(0.1, 1.0, 0.1), 600, 600)
    assert abs(got / ref - 1) <= rtol


def test_a_bounded_search_refuses_two_turning_points():
    """bounded_extreme asserts a single turning point instead of trusting a scan sample."""
    with pytest.raises(ValueError, match="sign changes"):
        M.bounded_extreme(np.sin, 0.0, 10.0)


def test_stored_claim():
    """A stored claim: the share of the capacity deficit the slow site accounts for."""
    share = load_claims(PAGE)["qm_gap_slow_site_frac"]
    assert 0.65 <= share <= 0.9
