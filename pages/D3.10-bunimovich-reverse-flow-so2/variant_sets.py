"""Cyclic states that the page reads instead of solving, computed with the page's own model.py.

The page solves the repaired set, variant 1 of the printed and balanced sets and the first row of the grid series itself
and compares them with these files. Run in the page directory, about 20 minutes on one core:

    python variant_sets.py            # all groups, writes data/variant-sets.csv
    python variant_sets.py series     # grid series of the balanced set, variant 2: data/convergence-series.csv
    python variant_sets.py sets       # one group (sets, periods or fine) to data/variant-sets-<group>.csv
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import model as M

READ = dict(x1=0.0102, th1=0.1015, th3=0.0264, th4=0.0619)       # data/bunimovich-1995-steady-exit.csv
COLUMNS = ("set", "x1_in", "cycle_min", "variant", "cells", "steps", "conversion_pct", "tmax_C", "half_cycles",
           "last_change_K", "halved_steps")


def rate_sets():
    """Rate constants of each set: printed, repaired, balanced (k-1..k-3 or k-1..k-4), one factor, forward moved."""
    K770 = M.step_equilibria(**READ)["K770"]
    f = M.balance_factor()
    return {"printed": M.K_PRINTED, "repaired": M.repaired(K770), "balanced": M.scaled(M.K_PRINTED, f, (4, 5, 6)),
            "balanced4": M.scaled(M.K_PRINTED, f, (4, 5, 6, 7)), "factor3.6": M.scaled(M.K_PRINTED, 3.6, (4, 5, 6, 7)),
            "forward": M.repaired(K770, move="forward")}


def group(name):
    """Yield (set name, case) of a group; a variant-1 case starts a new series."""
    k = rate_sets()
    fine = dict(n=200, nt=60)
    if name == "sets":
        for s in ("printed", "balanced", "balanced4", "factor3.6", "forward"):
            for i in range(1, 8):
                yield s, i, M.Case(k=k[s])
    elif name == "periods":
        for x, periods in ((0.06, (20, 80, 120)), (0.03, (20, 40, 80)), (0.09, (20, 40, 80, 120))):
            for t in periods:
                for i in (1, 2):
                    yield "repaired", i, M.Case(k=k["repaired"], xin=x, t_cycle=float(t))
    else:
        for s in ("repaired", "printed"):
            for i in range(1, 8):
                yield s, i, M.Case(k=k[s], **fine)
        for x in (0.03, 0.09):
            for i in (1, 2):
                yield "repaired", i, M.Case(k=k["repaired"], xin=x, **fine)


SERIES = ((120, 48), (200, 80), (300, 120))                       # cells, steps per half-cycle
SERIES_COLUMNS = ("set", "variant", "inertia", "x3_order", "cells", "steps", "conversion_pct", "tmax_C", "half_cycles",
                  "halved_steps")


def series_case(n, nt):
    """Balanced set, variant 2, with 1 % inertia in the quasi-steady rows and second-order convection of x3."""
    return M.Case(k=rate_sets()["balanced"], n=n, nt=nt, x3_linear=True).variant(2, inertia=0.01)


def series(path):
    """Refine cells and steps by one common factor, each from the cyclic state of variant 1."""
    start = M.solve(M.Case(k=rate_sets()["balanced"]))["start"]
    with open(path, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(SERIES_COLUMNS)
        for n, nt in SERIES:
            r = M.solve(series_case(n, nt), start)
            out.writerow(["balanced", 2, 0.01, 2, n, nt, f"{r['X']:.4f}", f"{r['Tmax']:.3f}", r["half_cycles"], r["halved"]])


def main(groups, path):
    base = M.solve(M.Case(k=rate_sets()["repaired"]))["start"]
    with open(path, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(COLUMNS)
        for g in groups:
            for s, i, case in group(g):
                if i == 1:
                    start = base if s == "repaired" else None     # a new set of constants starts from the hot bed
                r = M.solve(replace(case).variant(i), start)
                if i == 1:
                    start = r["start"]
                out.writerow([s, case.xin, f"{case.t_cycle:g}", i, case.n, case.nt, f"{r['X']:.4f}", f"{r['Tmax']:.3f}",
                              r["half_cycles"], f"{r['change']:.3f}", r["halved"]])
                f.flush()


if __name__ == "__main__":
    data = Path(__file__).resolve().parent / "data"
    if sys.argv[1:] == ["series"]:
        series(data / "convergence-series.csv")
    elif len(sys.argv) > 1:
        main(sys.argv[1:2], data / f"variant-sets-{sys.argv[1]}.csv")
    else:
        main(("sets", "periods", "fine"), data / "variant-sets.csv")
