"""Fast checks of model.py for page J3.7 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_full_model_against_collocation():
    """One solve at 0.6 A/cm2: the three water velocities of the collocation route."""
    s = M.full(0.6)
    for k in ("va", "vm", "vc"):
        ref, rtol = _check(f"full_J600_{k}_1e5")
        assert abs(1e5 * s[k] / ref - 1) <= rtol


def test_explicit_formula():
    """Eq. A-11 term by term, and the closed form with layers and gas moments against the full model."""
    ref, rtol = _check("a11_J400_vm_1e5")
    assert abs(1e5 * M.eq_a11(0.4)["vm"] / ref - 1) <= rtol
    assert abs(M.explicit(0.4)["vm"] / M.full(0.4)["vm"] - 1) < 2e-4


def test_stored_claim():
    """A stored claim: the upper edge of Eq. A-11."""
    assert abs(1e3 * M.closed_edges()["hi"] / load_claims(PAGE)["edge_a11_hi"] - 1) < 1e-9


def test_pure_oxygen():
    """``n2_o2 = 0`` is the limit of a small nitrogen ratio, in the closed form and in the full model; stored claim."""
    pure, trace = M.nafion_95(), M.nafion_95(n2_o2=1e-9)
    assert abs(M.explicit(0.4, pure)["vm"] / M.explicit(0.4, trace)["vm"] - 1) < 1e-7
    assert abs(M.full(0.4, pure)["V"] - M.full(0.4, trace)["V"]) < 1e-8
    assert abs(M.full(0.4, pure)["V"] / load_claims(PAGE)["n95_V"] - 1) < 1e-5
