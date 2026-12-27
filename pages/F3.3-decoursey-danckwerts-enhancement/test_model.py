"""Fast checks of model.py for page F3.3 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
from model import RenewalMarch, e20_residual, e21, e23_hikita_asai, q_from_ea  # noqa: E402

PAGE = HERE.name


def check_value(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_closed_forms():
    """Eq. (21) solves Eq. (20) and meets its check value; Eq. (23) and q likewise."""
    E = float(e21(24.0, 6.0))
    assert abs(e20_residual(E, 24.0, 6.0)) < 1e-14
    for name, x in (("E21_Ea6_M24", E), ("E23_HA_erf_Ea6_M24", e23_hikita_asai(24.0, 6.0)),
                    ("q_Bo_over_zAi_Ea6_r0.02", q_from_ea(6.0, 0.02))):
        ref, rtol = check_value(name)
        assert abs(x / ref - 1) < rtol
    assert abs(q_from_ea(6.0, 1.0) - 5.0) < 1e-12


def test_one_march():
    """A coarse march at the test condition: frozen B gives sqrt(1 + M); the full
    model lands within its coarse-grid error of the extrapolated check value and of
    the stored claim."""
    frozen = RenewalMarch(np.inf, 1.0, n=100, dsigma=0.08, theta_end=1e3).run()
    assert abs(frozen.danckwerts(24.0) / 5.0 - 1) < 2e-3
    h = RenewalMarch(5.0, 1.0, n=100, dsigma=0.08, theta_end=1e3).run()
    ref, _ = check_value("E_danckwerts_exact_Ea6_r1_M24")
    assert abs(h.danckwerts(24.0) / ref - 1) < 5e-4
    stored = load_claims(PAGE)
    assert abs(h.danckwerts(24.0) / stored["t_ED"] - 1) < 5e-4
    assert math.isclose(stored["t_ED"], ref, rel_tol=1e-6)


def test_first_cell_rule():
    """B frozen, D_B/D_A = 10: 2 sqrt(M) times the first cell at 0.5 keeps the error below 1 %; three times that does not."""
    m = 1.6e3
    for n, low, high in ((230, 0.0, 0.01), (76, 0.03, 0.2)):
        march = RenewalMarch(np.inf, 10.0, n=n, dsigma=0.08, theta_end=5e4)
        assert (2 * math.sqrt(m) * march.x_f[1] <= 0.5) == (n == 230)
        assert low < 1 - march.run().danckwerts(m) / math.sqrt(1 + m) < high


def test_bulk_gas_not_zero():
    """Bulk gas A_0 = 0.3 A_i, B frozen, rate a - A_0/A_i: the averages divided by
    1 - A_0/A_i give E = 1 without reaction and sqrt(1 + M) with it."""
    a0 = 0.3

    class BulkGas(RenewalMarch):
        rate = 1.0

        def _build_operators(self):
            self.bc[1]["d"][0] = a0                    # a = A_0/A_i at eta_max
            super()._build_operators()

        def _source(self, theta):
            return lambda u: np.stack([-self.rate * theta * (u[..., 0] - a0), 0 * u[..., 1]], axis=-1)

    class NoReaction(BulkGas):
        rate = 0.0

    for cls, expected in ((NoReaction, 1.0), (BulkGas, 5.0)):
        h = cls(np.inf, 1.0, n=100, dsigma=0.08, theta_end=1e3).run()
        assert abs(h.danckwerts(24.0) / (1 - a0) / expected - 1) < 2e-3
    assert abs(NoReaction(np.inf, 1.0, n=100, dsigma=0.08, theta_end=1e3).run().higbie(24.0) / (1 - a0) - 1) < 2e-3
