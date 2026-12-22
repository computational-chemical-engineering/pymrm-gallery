"""Cyclic states that the page reads instead of solving, computed with the page's own model.py.

The page solves variants 1 to 4 of the repaired set, variant 1 of the printed and balanced sets, one state of the group `fine`
and the first row of the grid series itself and compares them with these files. Run in the page directory, about an hour on one core:

    python variant_sets.py            # all groups, writes data/variant-sets.csv
    python variant_sets.py series     # grid series of the balanced set, variant 2: data/convergence-series.csv
    python variant_sets.py midbed     # coverages in the middle of the bed: data/midbed-coverages.csv
    python variant_sets.py sets       # one group (sets, plain200, periods or fine) to data/variant-sets-<group>.csv
"""

import csv
import sys
from pathlib import Path

import model as M

READ = dict(x1=0.0102, th1=0.1015, th3=0.0264, th4=0.0619)       # data/bunimovich-1995-steady-exit.csv
KM1 = 32                                                          # best of the scanned factors on k-1 alone, data/refit-scores.csv
COLUMNS = ("set", "x1_in", "cycle_min", "variant", "cells", "steps", "conversion_pct", "tmax_C", "half_cycles",
           "last_change_K", "halved_steps")


def rate_sets():
    """Rate constants of each set: printed, repaired, balanced (k-1..k-3 or k-1..k-4), one factor, forward moved,
    and k-1 alone times KM1."""
    K770 = M.step_equilibria(**READ)["K770"]
    f = M.balance_factor()
    return {"printed": M.K_PRINTED, "repaired": M.repaired(K770), "balanced": M.scaled(M.K_PRINTED, f, (4, 5, 6)),
            "balanced4": M.scaled(M.K_PRINTED, f, (4, 5, 6, 7)), "factor3.6": M.scaled(M.K_PRINTED, 3.6, (4, 5, 6, 7)),
            "forward": M.repaired(K770, move="forward"), "k-1 x32": M.scaled(M.K_PRINTED, KM1, (4,))}


FINE = dict(n=200, nt=80, x3_linear=True)                         # with 1 % inertia: the settings of the grid series
PLAIN200 = dict(n=200, nt=60)                                     # 200 cells with first-order convection of x3 and 5 % inertia


def group(name):
    """Yield (set name, variant, case) of a group; a variant-1 case starts a new series."""
    k = rate_sets()
    if name == "sets":
        for s in ("repaired", "printed", "balanced", "balanced4", "factor3.6", "forward", "k-1 x32"):
            for i in range(1, 8):
                yield s, i, M.Case(k=k[s])
        for x in (0.03, 0.09):
            for i in (1, 2):
                yield "repaired", i, M.Case(k=k["repaired"], xin=x)
    elif name == "periods":
        for x, periods in ((0.06, (20, 80, 120)), (0.09, (20, 40, 80, 120)), (0.03, (20, 40, 80))):
            for t in periods:
                for i in (1, 2):
                    yield "repaired", i, M.Case(k=k["repaired"], xin=x, t_cycle=float(t), **{**FINE, "nt": 160 if t > 40 else 80})
    else:                                                         # fine, or the same grid with the baseline settings: plain200
        grid = FINE if name == "fine" else PLAIN200
        for s in ("repaired", "printed") if name == "plain200" else k:
            for i in range(1, 8):
                yield s, i, M.Case(k=k[s], **grid)
        if name == "plain200":
            for x in (0.03, 0.09):
                for i in (1, 2):
                    yield "repaired", i, M.Case(k=k["repaired"], xin=x, **grid)


def variant(case, i):
    """Variant i of a case: 5 % of the inertia in the quasi-steady rows on the baseline grid, 1 % with the FINE settings."""
    return case.variant(i, inertia=0.01 if case.x3_linear else 0.05)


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


def midbed(path):
    """Coverages in the middle of the bed, variant 1 of five sets of constants, FINE settings."""
    k = rate_sets()
    start = M.solve(M.Case(k=k["repaired"]))["start"]
    with open(path, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(("set", "cells", "steps", "theta1", "theta2", "theta3", "theta4"))
        for s in ("repaired", "factor3.6", "k-1 x32", "balanced", "printed"):
            r = M.solve(M.Case(k=k[s], **FINE), start, keep=True)
            out.writerow([s, FINE["n"], FINE["nt"], *(f"{v:.4f}" for v in M.midbed(r))])
            f.flush()


def main(groups, path):
    base = M.solve(M.Case(k=rate_sets()["repaired"]))["start"]
    with open(path, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(COLUMNS)
        for g in groups:
            for s, i, case in group(g):
                if i == 1:
                    start = base if s == "repaired" else None     # a new set of constants starts from the hot bed
                r = M.solve(variant(case, i), start)
                if i == 1:
                    start = r["start"]
                out.writerow([s, case.xin, f"{case.t_cycle:g}", i, case.n, case.nt, f"{r['X']:.4f}", f"{r['Tmax']:.3f}",
                              r["half_cycles"], f"{r['change']:.3f}", r["halved"]])
                f.flush()


if __name__ == "__main__":
    data = Path(__file__).resolve().parent / "data"
    if sys.argv[1:] == ["series"]:
        series(data / "convergence-series.csv")
    elif sys.argv[1:] == ["midbed"]:
        midbed(data / "midbed-coverages.csv")
    elif len(sys.argv) > 1:
        main(sys.argv[1:2], data / f"variant-sets-{sys.argv[1]}.csv")
    else:
        main(("sets", "plain200", "periods", "fine"), data / "variant-sets.csv")
