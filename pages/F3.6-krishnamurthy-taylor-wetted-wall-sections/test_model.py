"""Fast checks of model.py for page F3.6 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402
import studies as S  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def _params():
    return S.parse_printed(load_data("printed-numbers.csv", page=PAGE, dtype=str))


def test_point_fluxes_against_check_values():
    p = _params()[0]
    n_ks = S.point_fluxes(p)[0]
    for i in range(3):
        ref, rtol = _check(f"pt_N{i + 1}_KS")
        assert abs(n_ks[i] / ref - 1) <= rtol


def test_fv_film_and_sections():
    p = _params()[0]
    n_ks = S.point_fluxes(p)[0]
    n_fv, _ = M.FilmFV(M.y_bulk(p), M.y_interface(p), M.kappa_matrix(p), 32).solve()
    assert np.max(np.abs(n_fv - n_ks)[:2] / np.abs(n_ks[:2])) < 1e-9
    y, _ = M.Column(p).sections_pymrm(6, "A")
    ref, rtol = _check("col_secA_y1_n006")
    assert abs(y[-1, 0] / ref - 1) <= rtol


def test_stored_claim():
    stored = load_claims(PAGE)["c2_N1_KS"]
    assert abs(stored / S.point_fluxes(_params()[0])[0][0] - 1) < 1e-9
