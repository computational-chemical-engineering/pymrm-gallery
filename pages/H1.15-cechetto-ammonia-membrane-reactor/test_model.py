"""Fast checks of model.py for page H1.15 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_exit_pressure_and_ceiling():
    """At the ceiling the exit hydrogen pressure equals the permeate pressure, and it is zero at p_p/P = 3/4."""
    for P, X in ((2.0, 1.0), (5.0, 0.98)):
        assert abs(M.p_exit(P, X, M.ceiling(P, 1.0, X)) - 1.0) < 1e-12
    assert abs(M.ceiling(4.0, 3.0)) < 1e-12


def test_reactor_against_marching():
    """One fast solve: the extrapolated pymrm recovery against scipy marching."""
    cl = M.Closure()
    rx = M.Reactor()
    assert abs(rx.run(cl, 5.0, 1.0)[1] - M.march(cl, 5.0, 1.0)[1]) < 2e-5
    assert rx.restarts == 0


def test_stored_claim():
    """A stored claim: the exit hydrogen pressure at 2 bar (Table 3)."""
    assert abs(M.p_exit(2.0, 0.988, 0.498) / load_claims(PAGE)["pexit_T3_P2"] - 1) < 1e-9
