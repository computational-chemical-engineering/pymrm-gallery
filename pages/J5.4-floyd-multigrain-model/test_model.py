"""Fast checks of model.py for page J5.4 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_frozen_particle():
    """Eq. 42, and the temperature rise at alpha_l = 1 against shooting."""
    ref, rtol = _check("fig8_eta_alpha30_beta0")
    assert abs(M.eta_l(900.0) / ref - 1) <= rtol
    ref, rtol = _check("rise_alpha1_b02_g20_K")
    assert abs(0.2 * 343.0 * M.Pellet(200).reaction(0.2, 20.0, alpha=1.0)["drop"] / ref - 1) <= rtol


def test_growing_particle():
    """One fast march with storage and film: depth of the loss against collocation."""
    m, _, back = M.loss_of(a02=M.A60, s=M.storage_number(), Bi=80.0)
    ref, rtol = _check("Emin_over_E0_A60_storage_film80")
    assert abs(m / ref - 1) <= rtol
    ref, rtol = _check("tau_back_A60_storage_film80")
    assert abs(back / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: the critical modulus of the quasi-steady slope."""
    assert abs(M.study_critical()["c16_alpha"] / load_claims(PAGE)["c16_alpha"] - 1) < 1e-7
