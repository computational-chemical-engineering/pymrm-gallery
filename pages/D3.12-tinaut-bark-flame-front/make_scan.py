"""Refit the front model for other closures, conditions and wall models.

Writes ``data/scan.csv``: per row the fit without heat loss and the fit to the
front speed and to the bed temperature 145 mm behind the front. Run it with
``python make_scan.py`` (about ten minutes). The page repeats three rows.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import (CONDITIONS, TG, BarkFront, Closures,  # noqa: E402
                   StoringTube, fit_to_tail, fit_without_wall, make_tube)

COLUMNS = ["kind", "label", "condition", "mixing_over_dp", "speed_mm_min", "target_K",
           "zeta_no_wall", "T145_no_wall_K", "Tmax_no_wall_K", "char_gone_no_wall",
           "zeta", "wall_W_m2_K", "outer_W_m2_K", "wall_share", "Tgas145_K",
           "T240_K", "char_gone", "speed_wall_removed_mm_min",
           "rms_T145_others_K", "rms_ln_speed_others", "others_burning"]

CO2 = {"char_to_co": 0.0}
SLOW = {"f_co2": 1 / 3, "f_steam": 1 / 3}
FAST = {"f_co2": 3.0, "f_steam": 3.0}
#: label: (closures, score the other conditions as well)
SINGLE = {
    "base": ({}, True),
    "void fraction 0.4": ({"void": 0.4}, False),
    "ka dp 0.35": ({"ka_dp": 0.35}, False),
    "ka dp 1": ({"ka_dp": 1.0}, False),
    "gasification x 1/3": (SLOW, False),
    "gasification x 3": (FAST, False),
    "other reading of Table 3": ({"f_co2": 0.273, "f_steam": 1.113 / 1.67}, False),
    "char burns to CO2": (CO2, False),
    "pyrolysis x 0.3": ({"f_pyrolysis": 0.3}, False),
    "pyrolysis x 3": ({"f_pyrolysis": 3.0}, False),
    "heat of pyrolysis 0.3 MJ/kg": ({"heat_pyrolysis": 0.3e6}, False),
    "solid conduction 0.1 W/m/K": ({"ks_const": 0.1}, False),
    "mixing length 1 dp": ({"mixing": 1.0}, False),
    "mixing length 2 dp": ({"mixing": 2.0}, True),
    "mixing length 3 dp": ({"mixing": 3.0}, False),
    "mixing length 4 dp": ({"mixing": 4.0}, True),
    "mixing length 4.4 dp": ({"mixing": 4.4}, False),
    "mixing length 4.6 dp": ({"mixing": 4.6}, True),
    "mixing length 5 dp": ({"mixing": 5.0}, False),
}
TOGETHER = {
    "gasification x 1/3, ka dp 1": ({**SLOW, "ka_dp": 1.0}, False),
    "void 0.4, pyrolysis x 3, heat 0.3 MJ/kg": (
        {"void": 0.4, "f_pyrolysis": 3.0, "heat_pyrolysis": 0.3e6}, False),
    "mixing 2 dp, gasification x 3": ({"mixing": 2.0, **FAST}, False),
    "mixing 2 dp, void 0.4": ({"mixing": 2.0, "void": 0.4}, False),
    "mixing 2 dp, ka dp 0.35": ({"mixing": 2.0, "ka_dp": 0.35}, False),
    "mixing 1 dp, char burns to CO2": ({"mixing": 1.0, **CO2}, False),
    "mixing 1.4 dp, char burns to CO2": ({"mixing": 1.4, **CO2}, False),
    "mixing 1.6 dp, char burns to CO2": ({"mixing": 1.6, **CO2}, False),
    "mixing 1.8 dp, char burns to CO2": ({"mixing": 1.8, **CO2}, True),
    "mixing 2 dp, char burns to CO2": ({"mixing": 2.0, **CO2}, False),
}
#: closures for which the mixing length is fitted at zeta 0.02 without heat loss
LOWEST = {
    "base": {},
    "ka dp 0.35": {"ka_dp": 0.35},
    "gasification x 3": FAST,
    "ka dp 0.35, gasification x 3": {"ka_dp": 0.35, **FAST},
    "ka dp 0.35, gasification x 3, void 0.4": {"ka_dp": 0.35, **FAST, "void": 0.4},
    "ka dp 0.35, gasification x 3, pyrolysis x 3": {
        "ka_dp": 0.35, **FAST, "f_pyrolysis": 3.0},
    "ka dp 0.35, gasification x 3, void 0.4, char burns to CO2": {
        "ka_dp": 0.35, **FAST, "void": 0.4, **CO2},
}
TUBES = [(40.0, 24e3, True), (50.0, 24e3, False), (60.0, 24e3, False),
         (40.0, 12e3, False), (25.0, 24e3, False), (80.0, 12e3, False)]
SPEED, TARGET = 13.48, 898.0        # C5, Fig. 7b and Fig. 5


def measured():
    """Speed (mm/min) and bed temperature 145 mm behind the front, per condition."""
    with open(HERE / "data" / "tinaut-2008-fig6-fig7-fig8.csv", encoding="utf-8") as f:
        speed = {r["condition"]: float(r["Vfront_exp_mm_min"])
                 for r in csv.DictReader(f)}
    with open(HERE / "data" / "tinaut-2008-fig5.csv", encoding="utf-8") as f:
        temp = {r["condition"]: 273 + (float(r["T_low_C"]) + float(r["T_high_C"])) / 2
                for r in csv.DictReader(f) if r["z_m"] == "0.295"}
    return speed, temp


def score_others(front):
    """Scores of the constants of a front at the conditions other than C5."""
    speed, temp = measured()
    dt, dv = [], []
    for name, (size, air) in CONDITIONS.items():
        if name == "C5":
            continue
        tube = None if front.tube is None else StoringTube(
            front.outer, front.tube.capacity, front.tube.conduction)
        other = BarkFront(size, air, front.zeta, front.wall, front.closures,
                          tube).solve(front)
        if other.converged:
            dv.append(np.log(other.speed / speed[name]))
            if name in temp:
                dt.append(other.behind(0.145) - temp[name])
    return {"rms_T145_others_K": f"{np.sqrt(np.mean(np.square(dt))):.1f}",
            "rms_ln_speed_others": f"{np.sqrt(np.mean(np.square(dv))):.4f}",
            "others_burning": str(len(dv))}


def record(kind, label, condition, speed, target, none=None, tail=None,
           closures=None):
    """One row of the table; a fit that was not found leaves blanks."""
    row = dict.fromkeys(COLUMNS, "")
    mixing = (closures or Closures()).mixing
    row.update(kind=kind, label=label, condition=condition,
               mixing_over_dp=f"{mixing:.4g}",
               speed_mm_min=f"{speed:.2f}", target_K=f"{target:.0f}")
    if none is not None:
        row.update(zeta_no_wall=f"{none.zeta:.5f}",
                   T145_no_wall_K=f"{none.behind(0.145):.2f}",
                   Tmax_no_wall_K=f"{none.highest():.2f}",
                   char_gone_no_wall=f"{none.char_gone():.4f}")
    if tail is not None:
        bare = BarkFront(*CONDITIONS[condition], tail.zeta, 0.0, closures).solve()
        row.update(zeta=f"{tail.zeta:.5f}", wall_W_m2_K=f"{tail.wall:.3f}",
                   outer_W_m2_K=f"{tail.outer:.3f}" if tail.tube else "",
                   wall_share=f"{tail.wall_share():.4f}",
                   Tgas145_K=f"{tail.behind(0.145, TG):.1f}",
                   T240_K=f"{tail.behind(0.24):.2f}",
                   char_gone=f"{tail.char_gone():.4f}",
                   speed_wall_removed_mm_min=f"{bare.speed:.3f}"
                   if bare.converged else "")
    return row


def attempt(function, *args, starts=(None,), **kwargs):
    """The first fit that converges from the given starts, or None."""
    for start in starts:
        try:
            return function(*args, start=start, **kwargs)
        except RuntimeError:
            continue
    return None


def closure_rows(kind, table, none0, tail0):
    """Both fits at C5 for every set of closures; each may start at the last one."""
    rows, last = [], tail0
    for label, (options, score) in table.items():
        c = Closures(**options)
        none = attempt(fit_without_wall, "C5", SPEED, c, starts=(none0,))
        tail = attempt(fit_to_tail, "C5", SPEED, TARGET, c, starts=(tail0, last))
        row = record(kind, label, "C5", SPEED, TARGET, none, tail, c)
        if score and tail is not None:
            row.update(score_others(tail))
        last = tail or last
        rows.append(row)
        print(row, flush=True)
    return rows


def lowest_no_wall(options, zeta=0.02, start=None):
    """Front without heat loss at a given zeta; the mixing length sets its speed."""
    state = [start]

    def gap(mixing):
        front = BarkFront(*CONDITIONS["C5"], zeta, 0.0,
                          Closures(**{**options, "mixing": mixing})).solve(state[0])
        if not front.converged:
            raise RuntimeError("no front at this mixing length")
        state[0] = front
        return front.speed - SPEED

    mixing = brentq(gap, 1.0, 6.0, xtol=1e-4)
    gap(mixing)
    return state[0]


def tail_fit_at(options, bracket, start, zeta=0.02):
    """Fit to speed and temperature at a given zeta: wall and mixing length."""
    state = [start]

    def gap(mixing):
        front = BarkFront(*CONDITIONS["C5"], zeta, state[0].wall,
                          Closures(**{**options, "mixing": mixing})).solve(state[0])
        state[0] = front.fit(SPEED, vary=[2])
        return front.behind(0.145) - TARGET

    gap(brentq(gap, *bracket, xtol=1e-5))
    return state[0]


def tube_rows(none0):
    """Fits with a tube that stores heat."""
    rows, last = [], None
    for wall, capacity, score in TUBES:
        starts = (last, None) if last is not None and capacity > 20e3 else (None, last)
        outer = 6.0 if last is None else max(last.outer, 0.5)
        tail = attempt(fit_to_tail, "C5", SPEED, TARGET, starts=starts,
                       tube=make_tube(capacity, outer), wall=wall)
        last = tail or last
        row = record("tube", f"tube {wall:.0f} W/m2/K, {capacity / 1e3:.0f} kJ/m2/K",
                     "C5", SPEED, TARGET, none0, tail)
        if score and tail is not None:
            row.update(score_others(tail))
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    """Compute all rows and write the CSV file."""
    none0 = fit_without_wall("C5", SPEED)
    tail0 = fit_to_tail("C5", SPEED, TARGET)
    rows = closure_rows("closure", SINGLE, none0, tail0)
    rows += closure_rows("together", TOGETHER, none0, tail0)
    for label, options in LOWEST.items():
        front = lowest_no_wall(options, start=none0)
        rows.append(record("lowest", label, "C5", SPEED, TARGET, front,
                           closures=front.closures))
    for label, options, bracket in (("char to CO", {}, (4.5, 4.9)),
                                    ("char to CO2", CO2, (1.7, 1.95))):
        near = tail0
        for mixing in np.linspace(0.5, bracket[0], 8):
            near = fit_to_tail("C5", SPEED, TARGET,
                               Closures(**options, mixing=float(mixing)), near)
        tail = tail_fit_at(options, bracket, near)
        rows.append(record("edge", f"zeta 0.02, {label}", "C5", SPEED, TARGET,
                           None, tail, tail.closures))
        rows[-1].update(score_others(tail))
        print(rows[-1], flush=True)
    for temp in (876.0, 923.0, 950.0, 1000.0, 1043.0):
        tail = attempt(fit_to_tail, "C5", SPEED, temp, starts=(tail0,))
        rows.append(record("mean bed", f"mean bed {temp:.0f} K", "C5", SPEED, temp,
                           none0, tail))
    rows += tube_rows(none0)
    speeds, temps = measured()
    for name, temp in temps.items():
        if name != "C5":
            rows.append(record(
                "condition", f"condition {name}", name, speeds[name], temp,
                attempt(fit_without_wall, name, speeds[name], starts=(none0,)),
                attempt(fit_to_tail, name, speeds[name], temp, starts=(tail0,))))
    with open(HERE / "data" / "scan.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
