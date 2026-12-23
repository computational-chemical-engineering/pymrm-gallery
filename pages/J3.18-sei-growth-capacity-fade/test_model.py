"""Fast checks of model.py and closed_form.py for page J3.18 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402
from gallery_utils import load_claims  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
RD = lambda n: pd.read_csv(HERE / "data" / f"{n}.csv", dtype=str, keep_default_na=False)  # noqa: E731
P = cf.printed(RD("pinson-2013-printed"), RD("ploehn-2004-table1"), RD("ploehn-2004-table3"))


def test_closed_forms_match_check_values():
    rows = cf.check_rows_closed(P)
    for name in ("L_lam_MP_eq23", "A_MP_D15_pred_over_printed", "S_n_printed", "G_60C_10yr_excess_quasi_steady"):
        assert abs(rows[name] / CHECK.loc[name, "value"] - 1) <= CHECK.loc[name, "rtol"]


def test_short_transient_march():
    r = M.SEILayer(0.01, n=20).march([1.0, 10.0], m=8)
    assert r["balance"] < 1e-12 and r["quadrature"] < 1e-12
    assert abs(r["s"][1] / CHECK.loc["T_P_s_t10", "value"] - 1) < 2e-4      # one coarse run, not extrapolated


def test_rate_override():
    class SecondOrder(M.SEILayer):
        def rate(self, cb):
            return cb * cb

    r = SecondOrder(1e-4, n=20).march([1.0, 10.0], m=8)
    s, t = r["s"], r["t"]
    cb = (np.sqrt(1 + 4 * s) - 1) / (2 * s)                      # quasi-steady face value: s cb^2 = 1 - cb
    # d t / d s = 1 / cb^2 integrated in closed form with p = 1 / cb, s = p^2 - p: t = p^4 / 2 - p^3 / 3 - 1/6
    p = 1 / cb
    assert np.all(np.abs((p ** 4 / 2 - p ** 3 / 3 - 1 / 6) / t - 1) < 1e-3)
    assert r["quadrature"] < 1e-12


def test_similarity_lambda():
    lam = M.SimilarityBVP(80).growth_constant(0.01)
    assert abs(lam / CHECK.loc["L_lam_P_eq23", "value"] - 1) < 1e-7


def test_stored_claim():
    stored = load_claims("J3.18-sei-growth-capacity-fade")
    assert abs(stored["k4_ratio"] / CHECK.loc["A_MP_D15_pred_over_printed", "value"] - 1) < 1e-9
