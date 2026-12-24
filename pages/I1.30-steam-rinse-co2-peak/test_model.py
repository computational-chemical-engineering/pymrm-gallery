"""Fast checks of model.py for page I1.30 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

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


def test_front_gas_and_shares():
    """The closed form of the four variants against the independent check rows."""
    y, s = M.split(M.Config())
    for v in M.VARIANTS:
        key = v.replace(" ", "_")
        ref, rtol = _check(f"front_yCO2_{key}_drawn_page")
        assert abs(y[v] / ref - 1) <= rtol
        if v != "full":
            ref, rtol = _check(f"share_{key}_drawn_page")
            assert abs(s[v] / ref - 1) <= rtol


def test_no_cause_no_rise():
    """Without uptake and without steam in the CO2 loading the gas behind the front equals the gas ahead."""
    iso = M.isotherm(M.Config())
    f = M.front_condition(0.2513, lambda a, b: (iso(a, 0.0 * b)[0], 0.0 * b), (0.2513, 0.2964), 2.4)
    assert abs(f) < 1e-14


def test_rinse_column():
    """One coarse rinse: the balances close and the peak is near the second route."""
    cfg = M.Config(extrapolate=False)
    r = M.rinse(cfg, "full", cfg.D_z, length=1.0, cells_per_m=50, steps=50)
    ref, _ = _check("column_peak_full_Dz0.0007")
    assert r["gap"] < 1e-9
    assert abs(r["peak"] / ref - 1) < 1e-2


def test_stored_claim():
    """A stored claim: the flow ratio over the hydrogen front."""
    cfg = M.Config()
    iso = M.isotherm(cfg)
    ratio = M.flow_ratio(cfg, iso, M.front_gas(iso, cfg.y_plateau, cfg.p))
    assert abs(ratio / load_claims(PAGE)["flow_ratio"] - 1) < 1e-9
