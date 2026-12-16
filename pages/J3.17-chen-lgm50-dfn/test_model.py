"""Fast checks of model.py and closed_form.py for page J3.17 (run with GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

import closed_form as cf  # noqa: E402
import model as M  # noqa: E402
from gallery_utils import load_claims  # noqa: E402

CHECK = pd.read_csv(HERE / "data" / "check_values.csv").set_index("name")
RD = lambda n: pd.read_csv(HERE / "data" / f"chen-2020-{n}.csv", dtype=str)  # noqa: E731
S = cf.printed(RD("table7"), RD("table9"), RD("text-numbers"), RD("table6"))
PT = cf.parameters(S, "tuned")


def test_closed_forms_match_check_values():
    rows = cf.check_rows_closed(S)
    for name in ("A_Qn_window_tuned_Ah", "A_ocv100_printed_V", "A_k_n_printed_over_eq20", "A_tau_relax_p_s"):
        assert abs(rows[name] / CHECK.loc[name, "value"] - 1) <= CHECK.loc[name, "rtol"]


def test_short_discharge_conserves_salt_and_lithium():
    m = M.DFN(PT, f=1)
    r = m.march(PT["I1C"], 10.0, nodes=(600.0,), t_end=600.0)
    y0, y = m.initial(), r["y"]
    q = PT["I1C"] * 600.0 / M.F_CONST
    assert abs(m.salt(y) / m.salt(y0) - 1) < 1e-12
    assert abs((m.lithium(y0, "n") - m.lithium(y, "n")) / q - 1) < 1e-12
    assert abs(m.voltage(r["nodes"][600.0], PT["I1C"]) / CHECK.loc["B_1C_V_600s_V", "value"] - 1) < 2e-3   # f = 1 is not converged


def test_stored_claim():
    stored = load_claims("J3.17-chen-lgm50-dfn")
    assert abs(stored["r2_Q_1C"] / CHECK.loc["B_1C_Qcut_Ah", "value"] - 1) < 1e-5
