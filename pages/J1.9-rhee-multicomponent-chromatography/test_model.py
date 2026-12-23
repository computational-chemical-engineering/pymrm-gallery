"""Fast checks of closed_form.py, model.py and studies.py for page J1.9 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402
import studies as S  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
EX = cf.examples_from_table(pd.read_csv(HERE / "data" / "rhee1970-examples.csv", dtype=str))
LAB = pd.read_csv(HERE / "data" / "rhee1970-fig-labels.csv", dtype=str)
PRINTED = dict(zip(LAB["label_id"], LAB["printed"]))


def test_separation_point_of_example_5_matches_the_check_values():
    """(9.21) twice gives x_gamma and tau_gamma of the check table, and the Rankine-Hugoniot ODE agrees."""
    E, ode, st = cf.ex5_study()
    assert abs(E.xg / CHECK.loc["R3_x_gamma", "value"] - 1.0) < 1e-10
    assert abs(E.tg / CHECK.loc["R3_tau_gamma", "value"] - 1.0) < 1e-10
    assert st["gap_gamma"] < 1e-10 and st["gap_alpha"] < 1e-10


def test_printed_tables_counts_match_the_check_values():
    """The count of printed omega within half a unit and of Fig. 16 labels within half a unit."""
    o = cf.r1_omega(EX)
    assert o["within"] == CHECK.loc["R1_count_omega_within_half_unit", "value"]
    g = cf.r1_fig16(PRINTED)
    assert g["within"] == CHECK.loc["R1_count_fig16_labels_within_half_unit", "value"]


def test_inversion_returns_the_concentrations():
    """f -> c is the exact inverse of c -> f on a random state."""
    rng = np.random.default_rng(0)
    c = rng.random((50, 3)) * 0.1
    f = M.f_of_c(c, M.K_EX)
    assert np.max(np.abs(M.c_of_f(f, M.K_EX) - c)) < 1e-14


def test_restart_from_a_bed_profile_equals_one_run():
    """Loading to tau = 3 and a second run from that profile with pure solvent give the state of one run with the switch."""
    pulse = S.cin_pulse()
    for sch in ("upwind", "minmod"):
        one = M.Chromatogram(100, 6.0, scheme=sch).run(pulse, S.ZERO, [3.0, 5.0])
        two = M.Chromatogram(100, 6.0, scheme=sch).run(S.cin_const(S.ZERO), one[3.0], [2.0])[2.0]
        assert np.max(np.abs(one[5.0])) > 1e-2
        assert np.max(np.abs(two - one[5.0])) < 1e-12


def test_initial_state_is_uniform_or_a_profile_of_the_grid():
    """A uniform state equals its tiled profile bit for bit; another shape raises."""
    ch = M.Chromatogram(20, 1.0)
    assert np.array_equal(ch.initial(S.FEEDV), ch.initial(np.tile(S.FEEDV, (20, 1))))
    with pytest.raises(ValueError):
        ch.initial(np.zeros((19, 3)))


def test_march_at_n100_reproduces_the_check_values_and_conserves():
    """Example 2 at n = 100 to tau = 3: cell values of both schemes against the check table, inventory exact."""
    for sch in ("upwind", "minmod"):
        ch = M.Chromatogram(100, 3.0, scheme=sch)
        c = ch.run(S.cin_const(S.FEEDV), S.ZERO, [3.0])[3.0]
        assert abs(c[30, 0] / CHECK.loc[f"V_ex2_{sch}_n100_tau3_cell30_c1", "value"] - 1.0) < 1e-8
        assert abs(ch.inventory().sum() / CHECK.loc[f"V_ex2_{sch}_n100_tau3_f_total", "value"] - 1.0) < 1e-10
        assert np.max(np.abs(ch.balance[3.0])) < 1e-12
