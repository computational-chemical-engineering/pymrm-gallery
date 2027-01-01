"""Further studies of page C2.2 (Fig. 7 above 2 bar and Fig. 9 at S/C 4.5, and the test of an intrinsic law), as functions of one
:class:`model.Case`, so that a break row is a call with one argument changed."""

from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline

from model import Case, ExcessVolume, ReformingLaw, R, approach_difference, one_minimum, one_root, rms


def study_fig7(k, detail=False):
    """Fig. 7 above 2 bar (823 K, S/C 4.5, 5,000 1/h) and the curves of Fig. 9 at S/C 4.5 (723 K) scored with one eta.

    Per pressure P (bar, rounded in the names): the drawn approach temperature, the model minus the drawn value (K), the eta
    that the drawn value needs, and the extra volume (%, the flux profile stretched over the longer bed) of the model and of the
    drawing. Without ``detail`` only 7 and 25 bar for the approach temperature and 25 bar for the volume.
    """
    c, o, sc = k.c, {}, k.c.fig7_scale
    pts = [(P, v * sc) for P, v in k.fig("fig7", "dTap") if P > 2.5 and (detail or min(abs(P - 7), abs(P - 25)) < 0.1)]
    q = np.array([(P, 4.5, 5000.0, 823.0, v, 7) for P, v in pts])
    gap = approach_difference(k, q, c.eta)[0] - q[:, 4]
    lo, hi = np.log(0.02), np.log(0.09)
    x = np.linspace(lo, hi, 9)
    f = CubicSpline(x, approach_difference(k, q, np.exp(x)[:, None]))
    for j, (P, v) in enumerate(pts):
        n = int(round(P))
        o[f"fig7_drawn_{n}bar_K"], o[f"fig7_gap_{n}bar_K"] = float(v), float(gap[j])
        o[f"fig7_eta_{n}bar"] = float(np.exp(one_root(lambda t: float(f(t)[j]) - v, lo, hi, "eta of a point of Fig. 7")))
    for P, v in k.fig("fig7", "excess_x10"):
        n = int(round(P))
        if P > 2.5 and (n in (7, 11, 15, 25) if detail else n == 25):
            e = k.bed(k.yy, P=P, eta=c.eta, eta_S=c.eta * c.eta_S_ratio).ch4()
            o[f"fig7_excess_{n}bar_pct"], o[f"fig7_drawn_excess_{n}bar_pct"] = float(ExcessVolume(k, P)(e)[0]), float(v / 10 * sc)
            if n == 25:  # the flux held at its outlet value beyond the outlet, instead of stretched over the longer bed
                o["fig7_excess_25bar_held_pct"] = float(ExcessVolume(Case(replace(c, excess_reading="held"), k.d), P)(e)[0])
    p9 = [(P, 4.5, 5000.0, 723.0, v, 9) for P, s_ in ((11, "11 bar"), (16, "16 bar"), (25.5, "25.5 bar")) for _, v in k.fig("fig9", s_)]
    p9 = np.array(p9)
    for P, g in zip(p9[:, 0], approach_difference(k, p9, c.eta)[0] - p9[:, 4]):
        o[f"fig9_gap_{str(P).replace('.0', '').replace('.', 'p')}bar_K"] = float(g)
    return o


def study_scale(k, factor=10.0, ER_test=None, tag=""):
    """What a refitted diffusivity absorbs: the profile of the design bed (Lam 66, T^0.5, 723 K) against the same bed with a law whose rate constants differ.

    Both rate constants of the test law at 1000 K are ``factor`` times those of Table 2 and its E_R is ``ER_test`` (J/mol, default
    Table 2's); Lam of the test law is fitted to the profile of CH4 over 51 positions. Returns the rms distance (% CH4) and the fitted Lam,
    under names that start with ``scale_`` and ``tag``.
    """
    c, th, z = k.c, k.th, np.linspace(0.0, 1.0, 51)
    ER = c.ER if ER_test is None else ER_test
    law = ReformingLaw(th, factor * c.kR0 * np.exp((ER - c.ER) / (R * 1000.0)), ER, factor * c.kS0, c.ES, c.dR, c.K_source)
    truth = k.pellet_beds([66.0], 0.5, Tin=723.0, take=lambda b: b.ch4(z))[0]
    dist = lambda x: rms(k.pellet_beds(66.0 / factor * np.exp(x), 0.5, Tin=723.0, law=law, take=lambda b: b.ch4(z), rtol=1e-5), truth, axis=1)  # noqa: E731
    x = np.linspace(-0.8, 0.8, 13)
    f = CubicSpline(x, dist(x))
    xm = one_minimum(lambda v: float(f(v)), x[0], x[-1], "Lam of the test law", n=41)[0]
    x = xm + np.linspace(-0.12, 0.12, 9)  # the distance itself on a finer scan around that minimum
    d = dist(x)
    f = CubicSpline(x, d)
    xm = one_minimum(lambda v: float(f(v)), x[0], x[-1], "Lam of the test law, refined", n=41)[0]
    return {f"scale_{tag}rms_pct": float(dist(np.array([xm]))[0]), f"scale_{tag}Lam": float(66.0 / factor * np.exp(xm))}
