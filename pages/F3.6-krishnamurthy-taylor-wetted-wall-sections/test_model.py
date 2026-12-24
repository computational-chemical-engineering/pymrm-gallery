"""Fast checks of model.py for page F3.6 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import fsolve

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


def _shooting_fluxes(y, alpha, K):
    """Maxwell-Stefan film by shooting on its matrix exponential; no function of model.py."""
    yi = alpha * y / np.sum(alpha * y)
    inv = 1.0 / K                                    # zero diagonal: K holds inf there

    def full(n):
        return np.array([n[0], n[1], -n[0] - n[1]])

    def miss(n):
        N = full(n)                                  # dy/deta = A y
        A = np.diag(inv @ N) - N[:, None] * inv      # -dy_i/deta = sum_j (y_j N_i - y_i N_j)/K_ij
        return (expm(A) @ y - yi)[:2]

    return full(fsolve(miss, (y - yi)[:2] * K[0, 1], xtol=1e-10))


def test_taller_column_of_another_mixture():
    p = dict(_params()[0], D12=0.8e-5, D13=2.1e-5, D23=1.7e-5)
    alpha, y = np.array([4.0, 1.8, 1.0]), np.array([0.2, 0.3, 0.5])
    col = M.Column(p, alpha=alpha, ystart=y, z0=0.0, zt=2.0)
    n = 40                                           # RK4 steps over 2 m
    h = 2.0 / n
    c = -col.perim / col.V

    def f(v):
        return c * _shooting_fluxes(v, alpha, col.K)

    for _ in range(n):
        k1 = f(y)
        k2 = f(y + 0.5 * h * k1)
        k3 = f(y + 0.5 * h * k2)
        y = y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + f(y + h * k3))
    assert np.max(np.abs(col.ode()(2.0) - y)) < 1e-5
    t40, t80 = (col.sections_pymrm(m, "A")[0][-1] for m in (40, 80))
    assert np.max(np.abs(t80 + (t80 - t40) / 3.0 - y)) < 1e-5
