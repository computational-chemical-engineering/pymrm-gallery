"""Synthetic runs with a known answer, to test the distance estimate of the rise (computed, not measured).

For each seed: the rates of set 259 of Rangarajan et al. (2017) at the 108 conditions of the page are multiplied by
(1 + a relative error of one size), the size chosen so that set 259 misses these rates by the printed sum of squares
(0.29e-4 x 108/75 (1/s)^2). The 63 energies are fitted freely, then the route share at the industrial condition is held
at 0.60 and at 0.90. All fits begin from the same nine sets: the printed sets 259, 15, 45, 248, 270, 482 and 483 (at
least one of each group) and the stored sets with the share held at 0.60 and 0.90; the held fits also from the best free
fit, and the free fits also from the best held fits. The real rise is the sum of squares of the held fit over that of the best free fit,
minus 1; the estimate is the squared distance of the held fit from the best free fit over the same sum of squares.

Usage, from the page directory:
    python data/make_synthetic.py run OUT.csv SEED [SEED ...]
    python data/make_synthetic.py merge data/c18-synthetic-runs.csv PART.csv [PART.csv ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent.name
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "shared"))

from gallery_utils import load_data  # noqa: E402
import model as M  # noqa: E402

MAX_NFEV = 600
HELD = (0.60, 0.90)
STARTS = ("set_259", "set_15", "set_45", "set_248", "set_270", "set_482", "set_483")
C24, C221 = "C2.4-graaf-methanol-synthesis", "C2.21-printed-rate-laws-co2-methanol-tube"


def setup():
    """Mechanism, conditions, box and the stored sets, as on the page."""
    mech = M.Mechanism(load_data("grabow-2011-steps.csv", page=PAGE), load_data("grabow-2011-si-species.csv", page=PAGE))
    table_s2, profile = load_data("rangarajan-2017-table-s2.csv", page=PAGE), load_data("c18-profile-sets.csv", page=PAGE)
    table5 = load_data("graaf-1988-table5.csv", page=C24)
    runs = M.stack(M.graaf_conditions(table5), M.feed6_conditions(table5, load_data("graaf-1988-fig4-feed6.csv", page=C221)))
    columns = [c for c in table_s2.columns if c.startswith("set_")]
    vectors = np.array([M.as_vector(mech, M.table_s2_energies(mech, table_s2, c)) for c in columns])
    printed = [M.table_s2_energies(mech, table_s2, c) for c in STARTS]
    return mech, printed, profile, runs, (vectors.min(axis=0), vectors.max(axis=0))


def misfit(sol, data, n):
    """Sum of squared differences of methanol and water from the data at the first ``n`` conditions."""
    return M.sum_of_squares(sol.methanol[:n], sol.water[:n], *data)


def draw(seed, mech, printed, profile, runs, box):
    """The 2 rows (held 0.60 and 0.90) of one synthetic draw."""
    n = len(runs["T"])
    cond = M.Reactors(mech, **M.stack(runs, M.INDUSTRIAL))
    s259 = cond.solve(printed[0])
    data_m, data_w, size = M.synthetic_runs(s259.methanol[:n], s259.water[:n], seed, M.SSR_PRIMARY * n / M.N_RUNS)
    data = (data_m, data_w)
    stored = {v: M.stored_energies(M.stored_row(profile, "route", "industrial", v)) for v in HELD}
    starts = [*printed, *stored.values()]

    def fit(start, share, weight):
        q = M.refit(mech, start, box, runs, M.INDUSTRIAL, share, weight=weight, target=data, max_nfev=MAX_NFEV)
        sol = cond.solve(q.energies)
        return misfit(sol, data, n), q, sol

    def best_of(tries):
        return min(tries, key=lambda t: t[0])

    free = [fit(e, 0.73, 0.0) for e in starts]
    held_tries = {v: [fit(e, v, 100.0) for e in (*starts, best_of(free)[1].energies)] for v in HELD}
    free += [fit(best_of(t)[1].energies, 0.73, 0.0) for t in held_tries.values()]
    s_free, q_free, sol_free = best_of(free)
    print(seed, "free", [round(1e6 * t[0], 1) for t in free], {v: [round(1e6 * t[0], 1) for t in x] for v, x in held_tries.items()}, flush=True)
    rows = []
    for held in HELD:
        tries = held_tries[held]
        s_held, q_held, sol_held = best_of(tries)
        distance = M.sum_of_squares(sol_held.methanol[:n], sol_held.water[:n], sol_free.methanol[:n], sol_free.water[:n])
        row = {"seed": seed, "error_size": size, "held": held, "reached": float(sol_held.route[n]),
               "free_route": float(sol_free.route[n]), "misfit_259_1e-6": 1e6 * misfit(s259, data, n),
               "misfit_free_1e-6": 1e6 * s_free, "misfit_held_1e-6": 1e6 * s_held, "distance_sq_1e-6": 1e6 * distance,
               "rise_real_percent": 100 * (s_held / s_free - 1), "rise_estimate_percent": 100 * distance / s_free,
               "capped_held": q_held.capped, "capped_free": q_free.capped,
               "capped_other": any(t[1].capped for t in tries) or any(t[1].capped for t in free),
               "evaluations_max": max([t[1].evaluations for t in tries] + [t[1].evaluations for t in free])}
        for tag, en in (("", q_held.energies), ("free_", q_free.energies)):
            row |= {f"{tag}Ea_R{k}": round(float(en.barrier[k - 1]), 4) for k in range(9, 50)}
            row |= {f"{tag}BE_{s}": round(float(b), 4) for s, b in zip(M.SURFACE, en.binding)}
        rows.append(row)
    return rows


if __name__ == "__main__":
    mode, out, *rest = sys.argv[1:]
    if mode == "run":
        args = setup()
        rows = []
        for seed in map(int, rest):
            rows += draw(seed, *args)
            print(seed, [(r["held"], round(r["reached"], 3), round(r["rise_real_percent"], 1), round(r["rise_estimate_percent"], 1),
                          r["capped_held"], r["capped_free"], r["capped_other"], r["evaluations_max"]) for r in rows[-2:]], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    elif mode == "merge":
        table = pd.concat([pd.read_csv(p) for p in rest]).sort_values(["seed", "held"])
        table["capped_held"] = table["capped_held"].astype(int)
        table["capped_free"] = table["capped_free"].astype(int)
        table["capped_other"] = table["capped_other"].astype(int)
        table.to_csv(out, index=False, float_format="%.6g")
