"""Fast checks of model.py for page J3.31 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_resolved_front():
    """Utilisation at delta 0.9525, J = 1 against the independent check row, and the charge balance."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    r = M.discharge_particle(M.ShellParticles(20, 0.9525), 0.0475, 100)
    assert abs(r["U"] / cv.loc["U_d0.9525_J1", "value"] - 1) < 2e-4
    assert abs(r["gap"]) < 1e-10


def test_stored_capacity():
    """One electrode discharge at 2.6 mA/cm2 reproduces the stored claim."""
    q = M.Electrode(M.Params()).discharge(2.6)["cap"][2.5]
    assert abs(q / load_claims(PAGE)["cap_2.6"] - 1) < 1e-4


def test_stored_factor():
    """The closed-form factor between solid solution and front is the stored claim."""
    from pymrm.checks import find_roots
    s = find_roots(lambda i: M.solid_utilisation(i) - 0.8, 0.1, 5.0, n_scan=8, xtol=1e-12)["roots"][0]
    assert abs(s / (M.j_of_u(0.8) * 0.0475) / load_claims(PAGE)["c6_closed"] - 1) < 1e-9


def test_phase_boundary_must_agree():
    """A particle left at its default delta is refused by an electrode with another phase boundary."""
    P = M.Params(delta=0.90)
    for cls in (M.ShellParticles, M.QuasiSteadyShell):
        with pytest.raises(ValueError, match="delta"):
            M.Electrode(P, cls())
    assert M.Electrode(P, M.QuasiSteadyShell(delta=P.delta)).particle.delta == M.Electrode(P).particle.delta == 0.90


def test_count_of_the_shell():
    """Counted at c_eq the pseudo-steady shell falls short of the resolved front by the stored claim."""
    P = M.Params()
    q = [M.Electrode(P, p).discharge(2.6)["cap"][2.5] for p in (None, M.QuasiSteadyShell(P.delta, count=P.delta))]
    assert abs((q[0] - q[1]) / load_claims(PAGE)["count_eq_2.6"] - 1) < 1e-2
