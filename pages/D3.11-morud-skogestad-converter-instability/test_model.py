"""Fast checks of model.py for page D3.11 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_rate():
    """Eqs. 7 to 9 against a check row."""
    ref, rtol = _check("rate_750K_c020_170bar")
    assert abs(float(M.rate(750.0, 0.2, 170.0, M.Data())[0]) / ref - 1) <= rtol


def test_printed_cells():
    """Both limits of Eqs. 3 and 4 on ten cells."""
    q = M.printed_scheme(n=10)
    for key in ("hopf", "fold"):
        ref, rtol = _check(f"cells10_{key}_p")
        assert abs(q[key] / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: the first limit of the resolved model."""
    assert abs(M.resolved()["hopf"] / load_claims(PAGE)["x1_hopf"] - 1) < 1e-6
