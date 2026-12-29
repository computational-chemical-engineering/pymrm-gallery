"""Writes the stored tables cycles.csv, closed-cycles.csv, steam-tests.csv, dry-scan.csv, orders.csv and
fixed-time.csv with the page's model.

COMPUTED values, not measurements. Run from anywhere:
``python make_tables.py [cycles heat closed tests test_variants dry orders fixed]`` (``heat`` appends to cycles.csv,
``test_variants`` to steam-tests.csv).
About half an hour on one core. The notebook reads the tables and recomputes a part of them.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import model as M  # noqa: E402

FULL, LOW = M.STEAM_FULL, 0.2 * M.STEAM_FULL
RATE = {"paper": 2e-4, "developers": 2e-3, "rival A": 2e-3, "rival B": 2e-3}
FLOWS = (0.0, 0.2, 0.4, 0.7, 1.0)


def case(law, f=0.0, k=None, **kw):
    """Case of a named law with ``f`` times the largest steam flow."""
    if "p_L" in kw:
        kw.setdefault("t3", M.T3[round(kw["p_L"] / 100)])
    return M.Case(law=M.LAWS[law], k_hot=k or RATE[law], steam=f * FULL, **kw)


def cycles():
    """Every cycle at its best desorption time."""
    jobs = []          # (study, label, law, case, cells)

    def add(study, law, cs, cells, label=""):
        jobs.extend((study, label, law, c, n) for n in cells for c in cs)
    for law in M.LAWS:
        add("main", law, [case(law, f) for f in FLOWS], (10, 20))
    add("one change", "developers", [case("developers", f, 2e-4) for f in FLOWS], (10, 20))
    add("fast", "paper", [case("paper", f, 2e-3) for f in (0, 0.2, 1)], (10, 20))
    add("pressure", "paper", [case("paper", 1, p_L=p) for p in (3e3, 8e3, 1e4, 2e4)], (10, 20))
    for law in ("paper", "developers"):
        add("cells", law, [case(law, f) for f in (0, 0.2)], (40,))
    for law in M.LAWS:
        add("stirred", law, [case(law, f) for f in (0, 0.2)], (1,))
        for p in (3e3, 1e4, 2e4):
            add("other vacuum", law, [case(law, f, p_L=p) for f in (0, 0.2)], (10,))
        for t1 in (4000.0, 6000.0, 8000.0, 10500.0):
            add("shorter adsorption", law, [case(law, f, t1=t1) for f in (0, 0.2)], (10,))
        for h in (2.1, 3.9):
            add("bed heater", law, [case(law, f, h_L=h) for f in (0, 0.2)], (10,))
    for law in ("developers", "rival A", "rival B"):
        for k in (2e-4, 5e-4, 1e-2):
            add("hot rate", law, [case(law, f, k) for f in (0, 0.2)], (10,))
    hi = replace(M.DEVELOPERS, scale=4.2 / 3.4)
    add("amine scale 4.2/3.4", "developers", [replace(case("developers", f), law=hi) for f in (0, 0.2)], (10,))
    lit = 25e-6 / (M.R * 368.15)                   # mol/s per Pa for 25 cm3/s at p_L and 95 degC
    add("steam read at p_L", "paper", [replace(case("paper", p_L=p), steam=f * lit * p)
                                       for f, p in ((0.2, 5e3), (1, 5e3))], (10, 20))
    add("steam in proportion to p_L", "paper", [replace(case("paper", 1, p_L=2e4), steam=4 * FULL)], (10, 20))
    add("radii 0.08 and 0.082 m", "paper", [case("paper", 1, R_in=0.08, R_out=0.082)], (10, 20))
    rows, seen = [], {}
    for cells in (1, 10, 20, 40):
        todo = [j for j in jobs if j[4] == cells]
        for i in range(0, len(todo), 12):
            part = todo[i:i + 12]
            key = [(j[0], j[1], j[3]) for j in part]
            guess = [seen[q] for q in key] if cells > 10 and all(q in seen for q in key) else None
            if cells == 40:
                guess = [seen["main", "", j[3]] for j in part]
            res = M.best_time([j[3] for j in part], cells, scan=(1500.0, 45000.0, 9), guess=guess)
            for (study, label, law, c, n), q, r in zip(part, key, res):
                seen[q] = r["t4"]
                rows.append(dict(study=study, law=law, k_hot_1_s=c.k_hot, steam_mol_s=c.steam, p_L_mbar=c.p_L / 100,
                                 t1_s=c.t1, h_L_W_m2_K=c.h_L, cells=n, t4_s=r["t4"],
                                 production_kg_h=r["production"], heat_J_kg=r["heat"],
                                 heat_no_wall_J_kg=r["heat_no_wall"], swing_mol_kg=r["swing"]))
            print(cells, i + len(part), len(todo), flush=True)
            pd.DataFrame(rows).to_csv(HERE / "cycles.csv", index=False, float_format="%.7g")


def closed():
    """The closed cycles of Wurzbacher et al. (2012) with the four laws and four heater coefficients."""
    m = pd.read_csv(HERE / "wurzbacher2012-cycles.csv")
    rows = []
    for law in M.LAWS:
        for h, n in ((3.0, 8), (6.1, 8), (12.0, 8), (18.3, 8), (6.1, 16)):
            cs = [M.lab_case(M.LAWS[law], RATE[law], T, rh, h) for T, rh in zip(m.T_ads_C, m.RH_pct)]
            r = M.Bed(cs, n).steady()[1]
            rows += [dict(law=law, h_L_W_m2_K=h, cells=n, T_ads_C=T, RH_pct=rh, released_mol_kg=x)
                     for T, rh, x in zip(m.T_ads_C, m.RH_pct, r["released"])]
            print(law, h, n, flush=True)
            pd.DataFrame(rows).to_csv(HERE / "closed-cycles.csv", index=False, float_format="%.7g")


TEST_RUNS = [("paper", 2e-4), ("paper", 2e-3), ("rival B", 2e-3), ("rival A", 2e-3), ("developers", 2e-3)]


PERIOD = {"steam for 0.5 h": 1800.0, "steam for 2 h": 7200.0, "steam for 4 h": 14400.0}
VARIANTS = {name: ({}, LOW) for name in PERIOD} | {f"adsorption {t1:.0f} s": (dict(t1=t1), LOW) for t1 in (4000.0, 8000.0)}


def tests(which=("page", "page, 20 cells", "100 mbar", "30 mbar", "slow heater, h_L 1.5 W/m2/K", "10 g bed of 2012, air at 40 % humidity", "85 degC",
                 "largest steam flow", "leak: a tenth of the smallest flow")):
    """The steam test and the gain of the cycle, for the page's bed and for others."""
    kinds = VARIANTS | {"page": ({}, LOW), "page, 20 cells": ({}, LOW), "100 mbar": (dict(p_L=1e4), LOW), "30 mbar": (dict(p_L=3e3), LOW),
             "slow heater, h_L 1.5 W/m2/K": (dict(h_L=1.5), LOW),
             "10 g bed of 2012, air at 40 % humidity": (None, LOW * 0.010 / M.Case().mass),
             "85 degC": (dict(T_H=358.15), LOW), "largest steam flow": ({}, FULL),
             "leak: a tenth of the smallest flow": ({}, 0.1 * LOW)}
    path = HERE / "steam-tests.csv"
    old = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    for name in which:
        kw, flow = kinds[name]
        cs = [M.lab_case(M.LAWS[law], k, 20.0, 40.0) if kw is None else case(law, 0.0, k, **kw) for law, k in TEST_RUNS]
        n = 20 if name.endswith("20 cells") else 10
        t = M.steam_test(cs, n, steam=flow, period=PERIOD.get(name))
        a = M.best_time(cs + [replace(c, steam=flow) for c in cs], n, scan=(1500.0, 60000.0, 9))
        rows = [dict(bed=name, law=law, k_hot_1_s=k, steam_mol_s=flow, before_mol_kg=t["before"][i],
                     with_steam_mol_kg=t["with_steam"][i], without_mol_kg=t["without"][i],
                     cold_before_mol_kg=t["cold_before"][i], cold_with_mol_kg=t["cold_with"][i],
                     cold_without_mol_kg=t["cold_without"][i],
                     gain=a[i + len(cs)]["production"] / a[i]["production"] - 1) for i, (law, k) in enumerate(TEST_RUNS)]
        old = pd.concat([old[old.bed != name] if len(old) else old, pd.DataFrame(rows)])
        print(name, flush=True)
        old.to_csv(path, index=False, float_format="%.7g")


def test_variants():
    """Steam for 0.5, 2 and 4 h instead of 1 h, and adsorption steps of 4000 and 8000 s (the gain is that of the same cycle)."""
    tests(tuple(VARIANTS))


def heat():
    """Cycles with a heat of CO2 adsorption of -90 kJ/mol (developers' isotherm) and -200 kJ/mol (paper's), 10 cells; appended to cycles.csv."""
    path = HERE / "cycles.csv"
    old = pd.read_csv(path)
    old = old[old.study != "heat of adsorption"]
    jobs = [(law, case(law, f, dH_c=dh)) for law, dh in (("developers", -90e3), ("paper", -200e3)) for f in (0.0, 0.2)]
    res = M.best_time([c for _, c in jobs], 10, scan=(1500.0, 45000.0, 9))
    rows = [dict(study="heat of adsorption", law=law, k_hot_1_s=c.k_hot, steam_mol_s=c.steam, p_L_mbar=c.p_L / 100, t1_s=c.t1,
                 h_L_W_m2_K=c.h_L, cells=10, t4_s=r["t4"], production_kg_h=r["production"], heat_J_kg=r["heat"],
                 heat_no_wall_J_kg=r["heat_no_wall"], swing_mol_kg=r["swing"]) for (law, c), r in zip(jobs, res)]
    pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False, float_format="%.7g")


def more_tests():
    """Only the rows with 20 cells of steam-tests.csv."""
    tests(("page, 20 cells",))


def dry():
    """The dry heating run for a range of rates and start loadings."""
    f = pd.read_csv(HERE / "wurzbacher2016-fig2.csv")
    c = {k: (g.t_min.to_numpy(float) * 60, g.T_C.to_numpy(float) + 273.15) for k, g in f.groupby("curve")}
    laws = {"paper": replace(M.PAPER, scale=3.40 / 4.20), "developers": M.DEVELOPERS_BATCH}
    rows = []
    for name, law in laws.items():
        for q0 in np.append(np.arange(0.28, 0.93, 0.06), (0.94, 1.0, 1.06, 1.12)):
            ks = (5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 2e-2)
            t, T, q = M.DryBed([(law, k, q0) for k in ks], c["wall"]).solve(dt=60.0)
            rows += [dict(law=name, start_mol_kg=q0, k_1_s=k, rms_K=M.score(t, T[:, i], *c["dry"]),
                          released_mol_kg=q[0, i] - q[-1, i]) for i, k in enumerate(ks)]
        print(name, flush=True)
        pd.DataFrame(rows).to_csv(HERE / "dry-scan.csv", index=False, float_format="%.6g")


def orders():
    """Grid and time-step study at a fixed desorption time of 8000 s, without steam and with the smallest flow."""
    rows = []
    for law in ("paper", "developers"):
        cs = [case(law, f, t4=8000.0) for f in (0, 0.2)]
        for share, cells, refine in ([(0.0, n, 1) for n in (5, 10, 20, 40)] + [(0.0, 10, r) for r in (0.5, 2, 4)]
                                     + [(0.5, n, 1) for n in (5, 10, 20, 40)]):
            r = M.Bed(cs, cells, refine=refine, downwind=share).steady(tol=1e-7)[1]
            rows += [dict(law=law, steam_mol_s=c.steam, downwind_share=share, cells=cells, refine=refine,
                          production_kg_h=r["production"][i], heat_J_kg=r["heat"][i],
                          heat_no_wall_J_kg=r["heat_no_wall"][i]) for i, c in enumerate(cs)]
            print(law, share, cells, refine, flush=True)
            pd.DataFrame(rows).to_csv(HERE / "orders.csv", index=False, float_format="%.9g")


def fixed():
    """Cycles at a fixed desorption time (12,000 s for the paper's isotherm, 8000 s for the others)."""
    rows = []
    cs = [(law, case(law, f, t4=12000.0 if law == "paper" else 8000.0))
          for law in ("paper", "developers", "rival A") for f in (0, 0.2, 1)]
    for cells in (10, 20):
        r = M.Bed([c for _, c in cs], cells).steady(tol=1e-6)[1]
        rows += [dict(law=law, steam_mol_s=c.steam, t4_s=c.t4, cells=cells, production_kg_h=r["production"][i],
                      heat_J_kg=r["heat"][i], swing_mol_kg=r["swing"][i]) for i, (law, c) in enumerate(cs)]
        pd.DataFrame(rows).to_csv(HERE / "fixed-time.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("cycles", "heat", "closed", "tests", "test_variants", "dry", "orders", "fixed"):
        globals()[name]()
