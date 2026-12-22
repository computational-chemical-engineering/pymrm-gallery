"""Fast checks of model.py for page C2.2 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _case():
    data = {f"fig{i}": load_data(f"numaguchi1988-fig{i}.csv", page=PAGE) for i in (3, 5, 6, 11)}
    data["thermo"] = M.Thermo(load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer"))
    return M.Case(M.C0, data)


def _compare(result):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    names = [n for n in result if n in cv.index]
    assert names
    for n in names:
        assert abs(result[n] / cv.value[n] - 1) <= cv.rtol[n], n


def test_law_outlets_and_pellet():
    """Table 2, Table 1 completed and the test-point pellet against the independent check rows."""
    k = _case()
    for study in (M.study_law, M.study_outlets, M.study_point):
        _compare(study(k))


def test_bed_with_pellets():
    """One bed with nested pellets, Lam 66 1/h, against the collocation rows."""
    _compare(M.study_L66(_case()))


def test_stored_claim():
    """A stored claim: the effectiveness factor behind the printed ratio 13.5."""
    assert abs(M.study_law(_case())["eta_from_13p5"] / load_claims(PAGE)["eta_from_13p5"] - 1) < 1e-9
