"""Fast checks of model.py for page C2.21 (GALLERY_OFFLINE=1, PYTHONPATH=shared)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from gallery_utils import load_claims, load_data  # noqa: E402
import model as M  # noqa: E402

PAGE = HERE.name
TABLE = load_data("slotboom-2020-si-table-e10.csv", page=PAGE)
RUNS, MEAS = M.runs_from_table(TABLE), M.measured(TABLE)


def _check(name):
    cv = load_data("check_values.csv", page=PAGE).set_index("name")
    return float(cv.loc[name, "value"]), float(cv.loc[name, "rtol"])


def test_rates():
    """Every law at one gas against the independent transcription."""
    gas = 40 * np.array([0.22, 0.012, 0.71, 0.022, 0.036, 0.0])
    for k, q in M.LAWS.items():
        rc, rb, ra = q.rates(gas, 493.0)
        for got, name in ((rc + ra, f"rate_methanol_{k}"), (rb, f"rate_shift_{k}")):
            ref, rtol = _check(name)
            assert abs(got / ref - 1) <= rtol


def test_pymrm_against_lsoda():
    """Six tubes on 50 and 100 cells, extrapolated, against LSODA."""
    r = RUNS.take(np.arange(0, 90, 15))
    a, b = (M.TubeBank(r, n).solve(M.LAWS["nestler"]) for n in (50, 100))
    assert np.abs(2 * b - a - M.tubes_lsoda(M.LAWS["nestler"], r)).max() < 1e-4


def test_stored_claim():
    """The score of Seidel's law equals the stored claim."""
    q = M.xs(M.tubes_lsoda(M.LAWS["seidel"], RUNS), RUNS.feed)
    assert abs(M.score(q, MEAS)[1] / load_claims(PAGE)["k3_S_seidel"] - 1) < 1e-4


def test_reuse():
    """predict warns outside the range and raises on wrong input; calibrate recovers known factors and refuses one run."""
    kw = dict(p=50, co2=1, h2=3, flow_mol_s=5e-5, catalyst_kg=1e-3)
    with pytest.warns(UserWarning, match="temperature outside"):
        M.predict("seidel", T=483.0, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M.predict("bussche", T=483.0, **kw)
    with pytest.raises(ValueError, match="in K"):
        M.predict("seidel", T=240.0, **kw)
    r = RUNS.take([18, 21])
    made = M.xs(M.tubes_lsoda(M.LAWS["graaf1988"], r, factors=(1.3, 4.0)), r.feed)
    assert np.allclose(M.calibrate(M.LAWS["graaf1988"], r, made), (1.3, 4.0), rtol=1e-3)
    with pytest.raises(ValueError, match="two runs"):
        M.calibrate(M.LAWS["graaf1988"], r.take([0]), made[:1])


def test_reuse_limits():
    """predict tells about CO in the feed and refuses a share outside 0 to 1; calibrate warns about odd factors and equilibrium."""
    kw = dict(p=50, h2=75, flow_mol_s=5e-5, catalyst_kg=1e-3)
    with pytest.warns(UserWarning, match="the feed has CO"):
        M.predict("bussche", T=483.0, co2=24.5, co=0.5, **kw)
    with pytest.raises(ValueError, match="share S"):
        M.predict("seidel", T=510.0, co2=22, co=3, quiet=True, **kw)
    with pytest.warns(UserWarning, match="temperature outside 451"):
        M.predict("seidel_refit", T=440.0, co2=1, **{**kw, "h2": 3})
    with pytest.warns(UserWarning, match="outside 0.05 to 20"):
        M.calibrate(M.LAWS["bussche"], RUNS.take([0, 3]), MEAS[[0, 3]])          # runs 141 and 144
    with pytest.warns(UserWarning, match="times that of equilibrium"):
        M.calibrate(M.LAWS["bussche"], RUNS.take([24, 27]), MEAS[[24, 27]])      # runs 165 and 168


def test_at_conversion():
    """The tube found for a conversion has that conversion."""
    r = RUNS.take([18, 60])
    n = M.at_conversion(M.LAWS["seidel"], r, [0.05, 0.10])
    assert np.allclose(M.xs(n, r.feed)[:, 0], [0.05, 0.10], rtol=1e-6)


def test_second_start():
    """A fit that runs away from the printed constants is found from the second start."""
    pair, law = [[71, 74]], M.LAWS["henkel_berty"]          # runs 212 and 215
    assert np.isnan(M.calibrate_groups(law, RUNS, MEAS, pair, again=None)).all()
    assert np.allclose(M.calibrate_groups(law, RUNS, MEAS, pair)[0], (0.157, 0.137), rtol=0.01)
