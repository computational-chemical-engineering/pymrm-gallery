"""Write data/film-cases.csv and data/film-scores.csv: the resolved films that are too slow for the notebook.

Every number comes from model.py. Run the five parts, then ``merge``:
``python make_film_cases.py 0`` ... ``4`` (about ten minutes each), ``python make_film_cases.py merge``.
"""

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import model as M

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.gettempdir()) / "j413_film_cases"
KEYS = ["study", "set", "change", "L_mm", "grid", "n", "Q_m3_d", "layer_um", "T_d", "kind"]
OUT = ["DO_g_m3", "NH4", "NO2", "NO3", "N2", "JO2", "Oc"]


def row(study, set_, L, change="none", grid="thin", n=100, Q=50.0, layer=0.0, T=2000.0, DO=None, hi=1.3):
    """Descriptors of one case."""
    r = dict(zip(KEYS, (study, set_, change, L, grid, n, Q, layer, T, "optimum" if DO is None else "point")))
    return dict(r, hi=hi) if DO is None else dict(r, DO_g_m3=DO)


def draws(count=12, seed=413):
    """Random sets of the constants that are unprinted, doubtful or uncertain (log-uniform ranges, CHOSEN)."""
    rng = np.random.default_rng(seed)
    span = dict(K_O2_NO=(0.1, 2.5), K_NO3=(0.05, 5), b_AN=(0.001, 0.015), b_NH=(0.04, 0.26), b_NO=(0.015, 0.12),
                mu_AN=(0.05, 0.1), K_O2_AN=(0.001, 0.1), K_NO2_AN=(0.01, 0.5), K_NO2_NO=(0.2, 8), K_O2_NH=(0.3, 1.6))
    for _ in range(count):
        c = {k: np.exp(rng.uniform(*np.log(v))) for k, v in span.items()}
        text = "; ".join(f"{k}={v:.3g}" for k, v in c.items())
        yield f"{text}; growth_NO={rng.choice(['K_O2_NH', 'K_O2_NO'])}; bulk={bool(rng.integers(2))}", round(float(rng.uniform(0, 40)), 1)


def cases():
    """All rows of film-cases.csv, longest first within each study."""
    R, both = [], ("printed", "refitted")
    for s in both:
        R += [row("thickness", s, L) for L in (0.35, 0.7, 0.85, 1.0, 1.5)]
        R += [row("thickness", s, L, n=200) for L in (0.7, 1.0, 1.5)]
        R += [row("equal cells", s, L, grid="equal", n=n, hi=1.6) for L in (0.7, 1.5) for n in (16, 32, 64)]
        R += [row("outer cell divided", s, L, grid="split", n=20) for L in (0.35, 0.7, 1.0, 1.5)]
        R += [row("load", s, 0.7, Q=Q) for Q in (25.0, 100.0, 200.0)]
        R += [row("design", s, 1.0, Q=81.0, layer=d, hi=2.4 if d else 1.3) for d in (0.0, 47.0, 60.0, 80.0)]
        R += [row("design", s, 1.0, Q=81.0, DO=1.3)]
        R += [row("design", s, 1.0, Q=81.0, n=200)] if s == "refitted" else []
        R += [row("thickness", s, L, n=50) for L in (0.7, 1.5)]
        R += [row("layer", s, L, layer=d, hi=2.4) for d in (20.0, 44.0, 80.0) for L in (0.7, 1.5)]
        R += [row("time", s, L, T=20000.0) for L in (0.7, 1.5)]
        R += [row("curve", s, L, DO=q) for L in (0.7, 1.5)
              for q in (0.2, 0.25, 0.3, 0.34, 0.36, 0.38, 0.4, 0.42, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0, 1.19, 1.2, 1.5)]
        R += [row("start", s, L, change=f"start={k}") for k in M.STARTS for L in (0.7, 1.5)]
        R += [row("density", s, L, change=f"rho={v}") for v in (25000.0, 100000.0) for L in (0.7, 1.5)]
    R += [row("flat top", "refitted", 1.5, n=200, DO=q) for q in (0.355, 0.365, 0.375, 0.385)]
    R += [row("long time", "printed", L, T=202000.0, DO=0.36) for L in (0.7, 0.85, 1.0, 1.5)]
    for c in ("bulk=False", "growth_NO=K_O2_NO", "flux_factor=1.0", "K_NO3=0.05", "K_NO3=5.0", "mu_AN=0.065", "b_AN=0.008"):
        R += [row("reading", "printed", L, change=c) for L in (0.7, 1.5)]
    R += [row("layer per run", "printed", L, layer=d, hi=2.4) for L, d in ((0.35, 10.0), (0.7, 28.0), (1.0, 50.0), (1.5, 105.0))]
    R += [row("layer grows with film", "printed", L, layer=round(L * 1e3 / 16 / 0.75, 1), hi=2.4) for L in (0.7, 1.5)]
    for text, d in draws():
        R += [dict(row("random draw", "printed", L, change=text, n=50, layer=d, hi=3.2), lo=0.05) for L in (0.7, 1.5)]
    for s in both:
        R += [row("thickness at a high load", s, L, Q=81.0, hi=2.4) for L in (0.7, 1.5)] + [row("thickness at a high load", s, 1.5, Q=200.0, n=n, hi=2.4) for n in (100, 200)]
    return R


def scores():
    """Rows of film-scores.csv: which constants, which grid, which layer."""
    e, t = ("equal", 8), ("thin", 50)
    P, K = M.PRINTED, replace(M.PRINTED, growth_NO="K_O2_NO")
    return [("printed", P, e), ("K* = K_O2_NO", K, e), ("b_AN 0.0077, b_NO 0.015", replace(P, b_AN=0.0077, b_NO=0.015), e),
            ("b_AN 0.008", replace(P, b_AN=0.008), e), ("refitted", M.REFIT, e),
            ("refitted, b_NO 0.003", replace(M.REFIT, b_NO=0.003), e), ("refitted, b_NO 0.0075", replace(M.REFIT, b_NO=0.0075), e),
            ("refitted, b_NO 0.06", replace(M.REFIT, b_NO=0.06), e),
            ("printed, no bulk reaction", replace(P, bulk=False), e), ("refitted, no bulk reaction", replace(M.REFIT, bulk=False), e),
            ("printed, resolved", P, t), ("refitted, resolved", M.REFIT, t),
            ("printed, resolved, layer 28 um", replace(P, layer=28e-6), t),
            ("refitted, resolved, layer 28 um", replace(M.REFIT, layer=28e-6), t)]


def fit_grid():
    """Scores on 8 cells over a grid of the two respiration constants, for either oxygen constant in the growth."""
    e = ("equal", 8)
    return [(f"{K}; b_AN={a}; b_NO={b}", replace(M.PRINTED, growth_NO=K, b_AN=a, b_NO=b), e)
            for K in ("K_O2_NH", "K_O2_NO") for a in (0.003, 0.0077, 0.012) for b in (0.003, 0.015, 0.06, 0.12)]


def collocation():
    """Optima and invasion levels of the steady film without cells."""
    out, P, R = [], M.PRINTED, M.REFIT
    for s, p, L, path, hi in (("printed", P, 0.35, (0.22, 0.23, 0.235), 0.26), ("printed", P, 0.7, (0.36, 0.37, 0.38), 0.40),
                              ("printed", P, 0.85, (0.37, 0.38, 0.39), 0.415), ("refitted", R, 0.7, (0.28, 0.29, 0.30), 0.33)):
        q = replace(p, L=L * 1e-3)
        try:
            o = M.SteadyFilm(q, path[0]).optimum(path, hi)
        except (RuntimeError, ValueError) as err:
            print("collocation", s, L, err, flush=True)
            continue
        out.append(dict(row("collocation", s, L, grid="collocation", n=0, T=np.inf), DO_g_m3=o["DO"], Oc=np.nan,
                        **{k: o[k] for k in ("NH4", "NO2", "NO3", "N2", "JO2")}))
    o = M.SteadyFilm(P, 0.36).invasion_level((0.37, 0.38, 0.395, 0.402), 0.415)
    out.append(dict(row("collocation", "printed", 0.7, grid="collocation", n=0, T=np.inf), kind="invasion", DO_g_m3=o))
    return out


def schemes():
    """Other ways to use about ten points: the optimum on each."""
    R = [dict(row("scheme", s, L, grid=g, n=n), lo=0.06 if g == "points" else 0.12, hi=1.6)
         for s in ("printed", "refitted") for g, n in (("three-point", 8), ("points", 10), ("equal", 10)) for L in (0.7, 1.5)]
    return R + [dict(row("scheme", s, L, grid=g, n=n), hi=3.6)
                for s in ("printed", "refitted") for g, n in (("nodes", 10), ("cosine", 8)) for L in (0.7, 1.5)]


def finished(kind, keys):
    """Rows of a stopped run, from files moved to the folder ``done``."""
    f = [pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in sorted((TMP / "done").glob(f"{kind}*.csv"))]
    return {tuple(str(r[k]) for k in keys): r for d in f for r in d.to_dict("records")}


def ident(r):
    """Key of a case: its descriptors, and the oxygen level when that is given."""
    return tuple(str(r[k]) for k in KEYS) + (str(r["DO_g_m3"]) if r["kind"] == "point" else "",)


def score(rows, data, traces, k):
    """Score constants on the eight figures with an oxygen axis and on the anammox curves of Fig. 3."""
    done, old = [], finished("scores", ["name"])
    for i, name, p, grid in rows:
        if (name,) in old:
            done.append(dict(old[name,], order=i))
            continue
        s = M.figure_scores(p, data, grid)
        done.append(dict(order=i, name=name, grid=grid[0], n=grid[1], mean=np.mean(list(s.values())), **{f"fig{a}": b for a, b in s.items()},
                         X_AN_3a=M.anammox_rms(p, traces, "3a", 0.6, grid), X_AN_3b=M.anammox_rms(p, traces, "3b", 2.0, grid)))
        M._CACHE.clear()
        pd.DataFrame(done).to_csv(TMP / f"scores{k}.csv", index=False)
    pd.DataFrame(done).to_csv(TMP / f"scores{k}.csv", index=False)


def part(k):
    """Compute a quarter of the cases and of the scores (0 to 3), or the grid of the fit (4)."""
    data = pd.read_csv(HERE / "data" / "hao-2002-do-scans.csv")
    traces = pd.read_csv(HERE / "data" / "hao-2002-fig3-traces.csv")
    TMP.mkdir(exist_ok=True)
    if k == 4:
        return score([(100 + i, *r) for i, r in enumerate(fit_grid())], data, traces, k)
    done, old = [], {ident(r): r for r in finished("cases", KEYS + ["DO_g_m3"]).values()}
    for i, r in enumerate(cases()):
        if i % 4 != k:
            continue
        if ident(r) in old:
            done.append(dict(old[ident(r)], order=i))
            continue
        try:
            o = M.case_row(r)
        except (ValueError, RuntimeError) as err:
            print("no optimum:", r["study"], r["set"], r["L_mm"], err, flush=True)
            o = {}
        done.append(dict(order=i, **{**r, **o}))
        M._CACHE.clear()
        pd.DataFrame(done).to_csv(TMP / f"cases{k}.csv", index=False)
    pd.DataFrame(done).to_csv(TMP / f"cases{k}.csv", index=False)
    if k == 0:
        extra = [dict(order=9000 + j, **r, **M.case_row(r)) for j, r in enumerate(schemes())]
        extra += [dict(order=10000 + j, **r) for j, r in enumerate(collocation())]
        pd.DataFrame(done + extra).to_csv(TMP / f"cases{k}.csv", index=False)
    score([(i, *r) for i, r in enumerate(scores()) if i % 4 == k], data, traces, k)
    print("part", k, "done", flush=True)


def merge():
    """Join the parts."""
    c = pd.concat([pd.read_csv(TMP / f"cases{k}.csv") for k in range(4)]).sort_values("order")
    c[KEYS + OUT].to_csv(HERE / "data" / "film-cases.csv", index=False, float_format="%.7g")
    s = pd.concat([pd.read_csv(TMP / f"scores{k}.csv") for k in range(5)]).sort_values("order")
    s.drop(columns="order").to_csv(HERE / "data" / "film-scores.csv", index=False, float_format="%.6g")
    print(len(c), "cases,", len(s), "scores")


if __name__ == "__main__":
    merge() if sys.argv[1] == "merge" else part(int(sys.argv[1]))
