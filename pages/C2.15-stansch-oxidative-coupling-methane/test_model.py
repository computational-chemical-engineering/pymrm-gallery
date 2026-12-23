"""Fast checks of model.py for page C2.15 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def test_elements():
    """The ten reactions conserve C, H and O."""
    assert abs(M.NU @ M.ELEMENTS.T).max() == 0


def test_stored_ratios():
    """The three ratios of Table 3 at the state of p. 2576 against the stored claims."""
    stored, r = load_claims(PAGE), M.ratios()
    for key, name in (("r5/r2", "r5_r2"), ("r6/r2", "r6_r2"), ("r6/r8", "r6_r8")):
        assert abs(r[key] / stored[name] - 1) < 1e-9


def test_two_routes():
    """One fast pymrm solve: largest C2 yield at 830 C against the oxygen route and the stored value."""
    c2 = M.c2_exhaustion(M.Kinetics(), 830)
    assert abs(c2 / load_claims(PAGE)["c2_830"] - 1) < 1e-6
    y = M.StanschPlugFlow(M.Kinetics(), 830, n=192).solve().on_faces()
    assert abs((y["Y_C2H6"] + y["Y_C2H4"]).max() - c2) < 0.1
