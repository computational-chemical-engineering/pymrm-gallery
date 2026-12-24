"""Fast checks of model.py for page F2.8 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    row = load_data("check_values.csv", page=PAGE).set_index("name").loc[name]
    return float(row["value"]), float(row["rtol"])


def test_kernels():
    """Hold-up, coalescence and both break-up rates against the independent check rows."""
    eps = M.dissipation(1.746)
    for name, value in (("phi_1.746", M.holdup(1.746)), ("K_0.02_0.05_c2_T_cm3_s", M.coalescence_kernel(0.02, 0.05, 1.746)),
                        ("b_0.05_1.746_1_s", float(M.prince_breakup(0.05, eps))), ("luo_total_0.05_1.746_1_s", float(M.luo_total(0.05, eps)))):
        ref, rtol = _check(name)
        assert abs(value / ref - 1) <= rtol, name


def test_column_against_collocation():
    """The pymrm column on two grids gives the upper-port volume of the check table and keeps the gas volume."""
    s = M.Balance(1.746)
    w = M.richardson_column(s, s.start(0.035517))
    ref, rtol = _check("V_top_c2_1.746")
    assert abs(s.mean(w) / ref - 1) <= rtol
    assert abs(w.sum() - 1) < 1e-12


def test_defects_enter():
    """A lost volume shows in the gas balance; a frozen dissipation rate turns the equilibrium curve around."""
    assert M.study_volume(replace(M.FAST, volume_lost=1e-3), 1.746, 0.035517)["c13_volume"] > 1e-4
    assert M.study_slope(replace(M.FAST, dissipation_at=3.493), (2.0,), 6)["c1_fine_step"] > 1


def test_stored_claim():
    """A stored claim: the gap of the scaling at equal hold-up."""
    stored = load_claims(PAGE)
    assert abs(M.study_scaling(M.FAST)["r3_exponent_max"] / stored["r3_exponent_max"] - 1) < 1e-6


def test_dispersed_port_follows_depth():
    """The defaults of ``dispersed_port`` follow ``Config.depth``: 120 and 100 cm at 200 cm, 320 and 300 cm at 400 cm."""
    tall = replace(M.FAST, depth=400.0)
    s = M.balance_at(1.746, tall)
    w0 = s.start(0.0355)
    assert abs(s.mean(M.dispersed_port(s, w0, 1.0, cells=20)) / s.mean(M.dispersed_port(s, w0, 1.0, 20, 320.0, 300.0)) - 1) < 1e-12
    assert s.mean(M.dispersed_port(s, w0, 1.0, cells=20)) != s.mean(M.dispersed_port(s, w0, 1.0, 20, 120.0, 100.0))


def test_dispersed_port_refuses_a_port_outside_the_domain():
    """A depth of 100 cm or less leaves no room above the upper port; a port above the surface is refused too."""
    s = M.balance_at(1.746, replace(M.FAST, depth=90.0))
    w0 = s.start(0.0355)
    for args in ((), (20, 120.0, 150.0)):
        try:
            M.dispersed_port(s, w0, 1.0, *args) if args else M.dispersed_port(s, w0, 1.0, cells=20)
        except ValueError:
            continue
        raise AssertionError("no ValueError")
