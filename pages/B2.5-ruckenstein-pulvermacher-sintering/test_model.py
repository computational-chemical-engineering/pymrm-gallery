"""Fast checks of model.py for page B2.5 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_capture_rate():
    """Quadrature against its check row, and the pymrm solve against the quadrature."""
    ref, rtol = _check("capture_exact_T1e+08")
    assert abs(M.capture_exact(1e8) / ref - 1) <= rtol
    a, b = (M.capture([1e8], None, n)[0] for n in (100, 200))
    assert abs((4 * b - a) / 3 / ref - 1) < 3e-4


def test_order_with_constant_diffusion():
    """Fixed pivots (Richardson) and the closed form against the check row, spread 1.5."""
    ref, rtol = _check("order_t_case3_sg1.5")
    assert abs(M.richardson(lambda q: M.Run(0.0, 1.5, q=q).order("t")) / ref - 1) <= rtol
    assert abs(M.ConstantKernel.from_lognormal(1.5).order("t") / ref - 1) <= rtol


def test_stored_claim():
    """A stored claim: the order of the example with both resistances (one logarithm, T11 = 1e8)."""
    kernel = M.mixed_kernel(2, 0.0172, F=lambda T, H=None: 1 / (1 / M.capture_exact(1e8) + (0 if H is None else 2 / np.asarray(H))))
    assert abs(M.Discrete(kernel).order("t") / load_claims(PAGE)["c20_order_t"] - 1) < 2e-3


def test_volumes_must_be_normalised():
    """Fresh volumes that are not in mean fresh volumes stop a run with both resistances."""
    kernel = M.mixed_kernel(2, 0.0172, F=lambda T, H=None: 1 / (20 + (0 if H is None else 2 / np.asarray(H))))
    with pytest.raises(ValueError, match="number-mean fresh volume"):
        M.Run(kernel, [(1.0, 4.19, 1.0)])
    assert M.Run(kernel, [(1.0, 1.0, 1.0)], q=3).te > 0
