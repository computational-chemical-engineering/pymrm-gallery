"""Fast checks of model.py for page B3.13 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name


def _runs(name, key, t, x, scale):
    d = load_data(name, page=PAGE)
    return {float(k): (g[t].to_numpy(float), g[x].to_numpy(float) * scale) for k, g in d.groupby(key)}


WAN = _runs("wan-2001-table4.csv", "koh_per_unit", "time_min", "conversion", 1.0)
FIG5 = _runs("kumar-guria-2005-fig5.csv", "koh_per_unit", "time_h", "conversion_percent", 0.01)


def test_heap_against_check_table():
    """One fast heap solve per charge: X(8 h) within the first-order step error of the check rows."""
    cv = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
    for m in (4.0, 2.0):
        a, b = (M.Heap(M.HeapCase(M=m), 40).march(8.0, s) for s in (48, 96))
        assert abs(2 * b["X"][-1] - a["X"][-1] - cv[f"heap_X8_M{m:g}_n1_D1e-08_dia25"]) < 2e-4
        assert b["balance"] < 1e-10


def test_start_with_the_koh_above_the_heap():
    """The same total KOH only in the clear liquid: it conserves KOH and the heap is slower than with an even start."""
    even, above = (M.Heap(M.HeapCase(start=s), 20).march(2.0, 24) for s in ("even", "above"))
    assert above["balance"] < 1e-10
    assert above["X"][-1] < even["X"][-1]
    with pytest.raises(ValueError):
        M.HeapCase(start="middle")
    with pytest.raises(ValueError):
        M.heap_spectral(M.HeapCase(start="above"))


def test_constant_per_unit_against_direct_integration():
    """An invented polymer: the constant per unit gives the shrinkage that the source's own density gives."""
    k, chain, rho, m_unit, a0, C = 3e-7, 9.0, 950.0, 0.31, 2e-3, 1500.0
    ku = M.k_per_repeat_unit(k, rho / chain, rho, m_unit)
    direct = solve_ivp(lambda t, r: [-k * C / (rho / chain)], (0, 50), [a0], rtol=1e-10).y[0, -1]
    assert abs(a0 - ku * C / (rho / m_unit) * 50 - direct) < 1e-12


def test_hours_against_integration():
    """The hours of both papers against scipy at the ends of their ranges."""
    cfg = M.Config()
    for m, X, X0 in ((1.0, 0.10, 0.0), (4.0, 0.20, 0.05), (3.0, 0.2, 0.03)):
        kc = 2 * cfg.w_k[0] * M.wan_area(cfg) / cfg.w_volume * 60
        h = M.hours_wan(X, m, WAN, X0)
        s = solve_ivp(lambda t, x: kc / 2 * (m - 2 * x), (0, h), [X0], rtol=1e-10, atol=1e-12)
        assert abs(s.y[0, -1] - X) < 1e-8
    f = M.fit_law(FIG5, "power", 2 / 3, True)
    for m, T, X in ((1.0, 403.0, 0.35), (6.0, 403.0, 0.6), (4.0, 383.0, 0.4), (4.0, 408.0, 0.5)):
        K = f["K"] * cfg.k_of_T(T) / cfg.k_of_T(403.0)
        h = M.hours_kumar(X, m, T, FIG5)
        s = solve_ivp(lambda t, x: K * (m - 2 * x) ** f["q"][0] * (1 - x) ** (2 / 3), (0, h), [0.0], rtol=1e-10, atol=1e-12)
        assert abs(s.y[0, -1] - X) < 1e-7


def test_inputs_on_the_wrong_side_raise():
    for call in (lambda: M.k_per_repeat_unit(1e-6, 1385.4, 1385.4, 0.192), lambda: M.kt_sphere(0.6, 1.0),
                 lambda: M.kt_flat(1.1, 4.0), lambda: M.HeapCase(solid=1.2), lambda: M.HeapCase(volume=1e-7),
                 lambda: M.HeapCase(rho_kg=7216.0), lambda: M.hours_wan(0.1, 6.0, WAN),
                 lambda: M.hours_wan(0.3, 4.0, WAN), lambda: M.hours_kumar(0.2, 2.0, 393.0, FIG5),
                 lambda: M.hours_kumar(0.2, 4.0, 420.0, FIG5)):
        with pytest.raises(ValueError):
            call()


def test_stored_claim():
    """A stored claim: the factor that extra KOH brings in Fig. 5."""
    assert abs(M.step_ratio(FIG5, 2.0, 4.0, 0.033, 0.20, True) / load_claims(PAGE)["step_kumar_3.3_20"] - 1) < 1e-9
    assert np.isclose(replace(M.Config(), k_chain=0.0).m_unit, 0.19199, atol=1e-5)


def test_chained_example():
    """Function 1 to kA to the heap, for Kumar and Guria at 403 K and 4 mol: the page's own base heap."""
    cfg = M.Config()
    k1 = M.k_per_repeat_unit(cfg.k_of_T(403.0), cfg.k_rho_molar, cfg.k_density, cfg.m_unit)
    kA = cfg.k_b * cfg.lam(4.0) * k1
    base = M.HeapCase()
    assert abs(kA / base.kA - 1) < 1e-8
    x = [M.Heap(replace(base, kA=k), 40).march(8.0, 48)["X"][-1] for k in (kA, base.kA)]
    assert abs(x[0] - x[1]) < 1e-8
    assert abs(M.Heap(replace(base, kA=k1), 40).march(8.0, 48)["X"][-1] - x[1]) > 1e-2


def test_upper_limit_of_the_count():
    with pytest.raises(ValueError):
        M.k_per_repeat_unit(1e-6, 0.05234, 1385.4, 0.192)
