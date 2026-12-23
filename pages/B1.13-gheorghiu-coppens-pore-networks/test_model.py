"""Fast checks of model.py for page B1.13 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_yield_against_finite_elements():
    """Self-similar 15 x 15 networks of porosity 0.90: Richardson limit against the check rows."""
    for law in M.LAWS:
        phi2, kw = M.case(law, 100.0)
        ref, rtol = _check(f"{law}_fra_eps0.90_Ystar")
        assert abs(M.extrapolated(M.self_similar(0.9, 4), phi2, kw)["Y"] / ref - 1) <= rtol


def test_segments_round_trip_and_content():
    """Networks survive the change to segments, and a fixed catalyst content is kept."""
    w, b = M.self_similar(0.7, 4)
    w2, b2 = M.from_segments(M.segments(w, b))
    assert np.allclose(w, w2) and np.allclose(b, b2) and abs(w.sum() + b.sum() - 1) < 1e-12
    q = np.random.default_rng(0).normal(size=16)
    assert abs(M.catalyst(M.from_segments(M.sizes(q, 0.3))) - 0.3) < 1e-12


def test_stored_claim():
    """A stored claim: the best molecular network over the best self-similar one."""
    c = M.compare("mol", with_uniform=False)
    assert abs(c["best"]["Y"] / c["ss"]["Y"] / load_claims(PAGE)["gap_mol"] - 1) < 1e-3
