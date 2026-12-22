"""Fast checks of model.py for page B2.6 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_groups():
    """Reduced groups of run 1 against the check rows."""
    q = M.constants(0)
    for k in ("tau", "Da", "Da1", "kappa", "M"):
        ref, rtol = _check(f"run1_{k}")
        assert abs(q[k] / ref - 1) <= rtol


def test_resolved_pellet():
    """One fast solve: pellet and reactor at TC and FC against collocation."""
    for tag in ("TC", "FC"):
        v = M.richardson(lambda n: M.condition(tag, n), 200)
        for x, k in zip(v, ("alpha", "dalpha", "uw")):
            ref, rtol = _check(f"{tag}_{k}")
            assert abs(x / ref - 1) <= rtol


def test_limits():
    """A thin front follows the shell, a small modulus the uniform law."""
    p = M.pellet(1, 400)
    assert abs(p.poison(0.05, 1.0)["alpha"][0] - (1 - np.exp(-1.0))) < 1e-4
    assert abs(p.poison(80.0, 500.0)["alpha"][0] - M.shell_limit(500.0, 80.0)[0]) < 0.02


def test_stored_claim():
    """A stored claim: the largest front thickness of the printed shell constants."""
    front = [M.constants(i)["DJ"] / M.constants(i)["kS"] / M.R_PELLET for i in range(5)]
    assert abs(max(front) / load_claims(PAGE)["c8_front_max"] - 1) < 1e-9
