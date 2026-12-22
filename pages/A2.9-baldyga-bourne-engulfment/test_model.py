"""Fast checks of model.py for page A2.9 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_semibatch_against_check_value():
    """Part I Table 2, a = 50, Da-bar = 0.1358, 20 feed parts."""
    ref, rtol = _check("I_T2_Da0.1358_sig20")
    assert abs(M.semibatch(50, 0.021, 0.1358, 20)[0] / ref - 1) <= rtol


def test_part_against_closed_form():
    """The integrated zone volume of one part equals the Kummer closed form."""
    A, Z, Da = M.PARTS[1]
    assert abs(M.zone(A, Z, 0.0, Da)[0] / M.zone_volume_kummer(A, Z, Da) - 1) < 1e-7


def test_stored_claim():
    """A stored claim: the steady stirred tank with four reactions, by pymrm newton."""
    xs, _, _ = M.tank_steady_newton(10, 0.105, 0.26)
    assert abs(xs / load_claims(PAGE)["c13_xs"] - 1) < 1e-6
