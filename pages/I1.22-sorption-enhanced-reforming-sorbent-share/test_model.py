"""Fast checks of model.py for page I1.22 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


@pytest.fixture(scope="module")
def kin():
    return M.Kinetics(load_data("xu-froment-1989-parameters.csv", page="C2.1-xu-froment-smr"))


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_base_bed_on_30_cells(kin):
    """One bed with and one without uptake give the share of the independent code on the same grid."""
    r = M.run_accounts([M.Case()], kin, 30)[0]
    ref, rtol = _check("printed_s6_share_n30")
    assert abs(r["share"] / ref - 1) <= rtol
    assert abs(r["balance"]) < 1e-2


def test_limit_and_stored_claim():
    """The limit against the check row and against the stored claim."""
    ref, rtol = _check("ceiling_share_450C_s6")
    assert abs(M.share_limit() / ref - 1) <= rtol
    assert abs(M.share_limit() / load_claims(PAGE)["n5_limit"] - 1) < 1e-9


def test_wrong_use_is_refused(kin):
    """Too short an end time and bad inputs raise; a temperature outside the isotherms warns."""
    kw = dict(F_CH4=M.F_BASE, ratio=6.0, P=445.7, U0=None, k=0.2, n=(15, 30))
    with pytest.raises(ValueError, match="not full"):
        M.bed_share(kin, 7.2, 14.8, T=723.15, t_end=60.0, **kw)
    with pytest.raises(ValueError, match="positive"):
        M.bed_share(kin, 7.2, -1.0, T=723.15, **kw)
    with pytest.warns(UserWarning, match="isotherms"):
        M.share_limit(873.15)
