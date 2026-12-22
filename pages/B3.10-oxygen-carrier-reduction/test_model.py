"""Fast checks of model.py for page B3.10 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from pymrm.checks import check_jacobian  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _source():
    cv = load_data("check_values.csv", page=PAGE)
    tables = [load_data(f"abad2007-table{i}.csv", page=PAGE, dtype=str) for i in (1, 2, 3, 4)]
    return M.Source(*tables, reference=dict(zip(cv.name, cv.value)))


def test_half_unit():
    """The half unit of the last printed digit, trailing zeros included."""
    for text, h in (("0.10", 5e-3), ("5.9e-6", 5e-8), ("33", 0.5), ("-1.03", 5e-3)):
        assert abs(M.half_unit(text) / h - 1) < 1e-12


def test_inventories_return():
    """The copper and iron inventories at the stated conversion, and one stored claim."""
    r = M.study_single(M.Config(), _source())
    assert r["c4_count"] == 8 and r["c4_count_alt"] == 0
    assert abs(r["c6_cost_max"] / load_claims(PAGE)["c6_cost_max"] - 1) < 1e-9


def test_particle():
    """One fast solve: t50 at phi2 = 1 from two grids against Chebyshev collocation."""
    ref = _source().reference["t50_phi2_1_sph1.0"]
    assert abs(M.richardson(M.t50(1.0, 1.0, True, 20), M.t50(1.0, 1.0, True, 40)) / ref - 1) < 1e-6


def test_gas_jacobian():
    """The Jacobian of the pore-gas residual against central differences, away from the solution."""
    p = M.CarrierParticle(0.8, True, 12)
    base = np.linspace(0.9, 0.6, 12).reshape(p.shape)

    def fun(u):
        def source(v):
            return 2.0 * p.grain_surface(base - 0.01 * v**0.8) * v**0.8
        f, jac = p.numjac(source, u.reshape(p.shape))
        return p.lap @ u.ravel() + p.lap_bc - f.ravel(), p.lap - jac
    assert check_jacobian(fun, np.linspace(0.5, 0.9, 12))["ok"]
