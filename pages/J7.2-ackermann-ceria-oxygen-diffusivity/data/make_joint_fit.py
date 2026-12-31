"""Joint fit of oxygen-exchange laws to four weight curves of Ackermann et al. (2014), 1723 K.

Makes j72-joint-fit-constants.csv (computed, not measured) from the data files in THIS folder.
numpy and scipy only. Run:  python make_joint_fit.py [line|jump ...]   (default: both readings, about an hour)

Runs (all a finite cylinder of ceria, step in oxygen pressure at 1723 K):
  A   Fig. 7a, large cylinder, 0.69 to 1.31e-3 atm.  Surface value: circles of Fig. 7a. Weight: vector line of the SI figure.
  B1  Fig. 4 setup 1, large cylinder, 1.10e-3 atm step. Surface value: measured gas (GC), converted with Eq. 15. Weight: symbols.
  B3  Fig. 4 setup 3, small cylinder, same step.
  S   SI Fig. S5, large cylinder, 0.35 atm. Surface value: gas rising to 0.35 atm with a 5 s lag (not printed, assumed).
Model (cm, s): d(delta)/dt = div( D grad delta ), flux at the surface -D dn(delta) = k (delta_s - delta_eq).
  D = Z 0.015^(m-1) / delta^m  (m = 1 is Eq. 7 of the paper: D = Z/delta, Z in cm2/s), k = k1 (p/1.31e-3 atm)^n in cm/s.
  k = None: the surface is at equilibrium (Eq. 11 of the paper), Z = None: no diffusion resistance (D infinite).
Score of a run = rms(model - measured weight) / (swing of the run), on a uniform time grid through the data points.
Shift: the measured weight is read at t + shift (the gas between the switch and the first gas sample is unknown).
  'per run'   : one shift per run, A in +-0.25 min, B in +-1.2 min (gas sampled every 1.2 min), S in -0.33 to 0 min (steps of 0.05).
  'common'    : A as before; ONE shift for B1 and B3 together; S at -0.03 min.
Fit: Nelder-Mead on the logarithm of the constants, minimising the root mean square of the scores of the runs fitted (joint score).
Reading of the surface value between t = 0 and the first gas sample: 'line' (straight line) or 'jump' (the first sample from t = 0).
"""
import os, sys, csv, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
RG = 8.314
ZP = 8.07e-5/60                                   # printed Z of Eq. 8 at 1723 K, cm2/s (Fig. 8a)
BIG = (.5475, .36)                                # radius, HALF length (cm); Table 1: 2R 1.095, L 0.72
SMALL = (.31, .175)                               # 2R 0.62, L 0.35
GRID = 9                                          # finite volumes per direction (fit); 16 for the final scores


def VS(g):                                        # volume over surface of the cylinder
    return 1/(2/g[0]+1/g[1])


# ---------------------------------------------------------------- solver: cylinder, Kirchhoff variable, finite volumes
class Cyl:
    """Finite volumes on (r, x), stretched towards the surface, symmetric about r = 0 and the mid plane.
    d(delta)/dt = div grad Phi(delta), Phi = int D d(delta); surface cell faces carry the flux of the surface condition."""
    def __init__(s, g, n=GRID, p=1.7):
        R, H = g
        f = 1-(1-np.linspace(0, 1, n+1))**p; rf = R*f; xf = H*f
        rc = .5*(rf[1:]+rf[:-1]); xc = .5*(xf[1:]+xf[:-1])
        Ar = 2*np.pi*rf; Vr = np.pi*np.diff(rf**2); dx = np.diff(xf); s.n = n
        V = np.outer(Vr, dx); s.V = V.ravel()/V.sum(); I = np.arange(n*n).reshape(n, n); a, b, c = [], [], []

        def link(i, j, G):
            a.extend([i, i, j, j]); b.extend([j, i, i, j]); c.extend([G, -G, G, -G])
        for i in range(n-1):
            for j in range(n):
                link(I[i, j], I[i+1, j], Ar[i+1]*dx[j]/(rc[i+1]-rc[i])); link(I[j, i], I[j, i+1], Vr[j]/(xc[i+1]-xc[i]))
        Vv = V.ravel(); s.L = sp.csr_matrix((np.array(c)/Vv[np.array(a)], (a, b)), (n*n, n*n))
        s.fi = np.r_[I[-1, :], I[:, -1]]; s.Af = np.r_[Ar[-1]*dx, Vr]                       # surface cells: side, end
        s.h = np.r_[np.full(n, R-rc[-1]), np.full(n, H-xc[-1])]
        s.B = sp.csr_matrix((s.Af/Vv[s.fi], (s.fi, np.arange(2*n))), (n*n, 2*n))

    @staticmethod
    def phi(d, Z, m):
        return Z*np.log(d) if m == 1 else Z*d**(1-m)/(1-m)

    def run(s, d0, deq, t, Z, k=None, m=1., rtol=1e-6):
        """Mean delta at the times t (s), t[0] = 0.  deq(t): surface value at equilibrium; k(t): rate or None."""
        kf = (lambda q: k) if not callable(k) else k

        def surf(tt, c):                                                                   # flux out of the surface cells
            e = deq(tt); D = lambda d: Z*d**-m
            if kf(tt) is None:
                ds = np.full(len(c), e); return ds, (s.phi(c, Z, m)-s.phi(ds, Z, m))/s.h, D(c)/s.h
            kk = kf(tt); ds = .5*(c+e); pc = s.phi(c, Z, m)
            for _ in range(30):                                                           # Newton for the surface value
                F = (pc-s.phi(ds, Z, m))/s.h-kk*(ds-e); dF = -D(ds)/s.h-kk; st = F/dF; ds = np.clip(ds-st, .3*ds, 3*ds)
                if np.max(np.abs(st)/ds) < 1e-11:
                    break
            return ds, kk*(ds-e), kk*(D(c)/s.h)/(D(ds)/s.h+kk)

        def f(tt, d):
            d = np.maximum(d, 1e-9); _, J, _ = surf(tt, d[s.fi]); return s.L@s.phi(d, Z, m)-s.B@J

        def jac(tt, d):
            d = np.maximum(d, 1e-9); _, J, dJ = surf(tt, d[s.fi])
            return (s.L@sp.diags(Z*d**-m)-s.B@sp.csr_matrix((dJ, (np.arange(len(dJ)), s.fi)), (len(dJ), len(d)))).tocsc()
        q = solve_ivp(f, (t[0], t[-1]), np.full(s.n**2, d0), method='BDF', t_eval=t, jac=jac, rtol=rtol, atol=1e-9)
        assert q.success, q.message
        return s.V@q.y


def lump(g, d0, deq, t, k, sub=4):
    """No diffusion resistance: d(delta)/dt = -k (S/V) (delta - delta_eq(t)), exponential steps."""
    kf = (lambda q: k) if not callable(k) else k; o = [d0]; d = d0
    for a, b in zip(t[:-1], t[1:]):
        q = np.linspace(a, b, sub+1)
        for u, v in zip(q[:-1], q[1:]):
            w = .5*(u+v); E = np.exp(-kf(w)/VS(g)*(v-u)); e = deq(w); d = e+(d-e)*E
        o.append(d)
    return np.array(o)


# ---------------------------------------------------------------- data
def col(name, ncol=2):
    """Columns of a csv of this folder as float arrays (empty cell: nan)."""
    rows = list(csv.reader(open(os.path.join(HERE, name))))[1:]
    a = np.array([[float(v) if v.strip() else np.nan for v in r] for r in rows]).T
    return a[:, np.argsort(a[0], kind='stable')]      # the vector lines of the SI figure have one point out of order


def surface_value(t_min, y, reading):
    """delta_eq(t), t in s, from gas samples: straight line ('line') or first sample from t = 0 ('jump')."""
    x = np.array(t_min)*60.; y = np.array(y, float)
    if reading == 'jump':
        x = np.r_[0, 1e-3, x[1:]]; y = np.r_[y[0], y[1], y[1:]]
    return lambda s_: float(np.interp(s_, x, y))


def pressure(d, d_ref, p_ref):                    # pressure of the equilibrium delta, Eq. 15 exponent 0.2168 at 1723 K
    return p_ref*(d/d_ref)**(-1/.2168)


def build_runs(reading):
    deq_p = lambda p: 10**-(.2168*np.log10(p)+2.4585)           # Eq. 15 at 1723 K
    R = {}
    # A: Fig. 7a. Circles at 1..40 min; t = 0 value: first point of the vector weight line (0.01706).
    tw, dw = col('ackermann-2014-figS5-121.csv'); t7, sq7, ci7, ln7 = col('ackermann-2014-fig7a.csv')
    ok7 = np.isfinite(ci7)                                      # the circle has no reading at one of the times of the squares
    d0 = dw[0]; tc = np.r_[0, t7[ok7][1:]]; gc = np.r_[d0, ci7[ok7][1:]]; b = surface_value(tc, gc, reading); tt = np.arange(.25, 20.1, .25)
    R['A'] = dict(g=BIG, d0=d0, b=b, p=lambda s_, b=b, e=gc[-1]: pressure(b(s_), e, 1.31e-3), w=np.c_[tt, np.interp(tt, tw, dw)],
                  sw=d0-gc[-1], sh=(-.25, .25), T=21.)
    # B1, B3: Fig. 4. Weight symbols are joined by straight lines and read on a grid of 0.5 min inside the data range.
    for name, g, setup in (('B1', BIG, 1), ('B3', SMALL, 3)):
        gt, gg = col(f'ackermann-2014-fig4-setup{setup}-gas.csv'); wt, ww = col(f'ackermann-2014-fig4-setup{setup}-weight.csv')
        d0 = deq_p(1.10e-3); b = surface_value(gt, d0+gg*1e-3, reading)
        tt = np.arange(max(.5, np.ceil(wt[0]*2)/2), wt[-1]+1e-9, .5)
        R[name] = dict(g=g, d0=d0, b=b, p=lambda s_, b=b, d0=d0: pressure(b(s_), d0, 1.10e-3), w=np.c_[tt, d0+np.interp(tt, wt, ww*1e-3)],
                       sw=-gg[-1]*1e-3, sh=(-1.2, 1.2), T=21.)
    # S: SI Fig. S5, 0.35 atm. Gas model: p rises from 2.3e-3 to 0.35 atm with a 5 s lag (assumed); delta_eq by the power law
    # through the two ends (0.0134 at 2.3e-3 atm, 0.00387 at 0.35 atm).
    ts, ds = col('ackermann-2014-figS5.csv')[:2]; e0, e1 = .0134, .00387
    p = lambda s_: .35-(.35-2.3e-3)*np.exp(-s_/5.); al = np.log(e0/e1)/np.log(.35/2.3e-3)
    tt = np.r_[np.arange(.1, 2., .1), np.arange(2, 6.1, .5)]; ok = np.isfinite(ds)
    R['S'] = dict(g=BIG, d0=e0, b=lambda s_: e0*(p(s_)/2.3e-3)**-al, p=p, w=np.c_[tt, np.interp(tt, ts[ok], ds[ok])], sw=e0-e1,
                  sh=(-.33, 0.), T=6.5)
    return R


# ---------------------------------------------------------------- laws and scores
# x -> (Z, k1, n, m); Z in cm2/s, k1 = k at 1.31e-3 atm in cm/s.  Start values and number of parameters.
LAWS = {
    'Z_only': ('D = Z/delta, surface at equilibrium (printed form, refitted)', lambda x: (np.exp(x[0]), None, 0, 1), [-13.5]),
    'Z_m': ('D = Z 0.015^(m-1)/delta^m, surface at equilibrium', lambda x: (np.exp(x[0]), None, 0, x[1]), [-13.3, 2.]),
    'k_const': ('surface rate only, k constant', lambda x: (None, np.exp(x[0]), 0, 1), [-7.]),
    'k_p_n': ('surface rate only, k = k1 (p/1.31e-3 atm)^n', lambda x: (None, np.exp(x[0]), x[1], 1), [-7., .4]),
    'Z_k': ('both, k constant', lambda x: (np.exp(x[0]), np.exp(x[1]), 0, 1), [-12.5, -6.5]),
    'Z_k_p_n': ('both, k = k1 (p/1.31e-3 atm)^n', lambda x: (np.exp(x[0]), np.exp(x[1]), x[2], 1), [-11.8, -6.7, .6]),
}
_CYL = {}


def sim(r, Z, k0, n, m, grid=GRID, rtol=1e-5):
    """Mean delta of run r on the fit time grid (0, 0.05, 0.1, 0.2 .. 1.9 min in 0.1, then 0.25 min), in s."""
    t = np.r_[0, .05, .1, np.arange(.2, 2, .1), np.arange(2, r['T'], .25)]*60.
    k = None if k0 is None else (lambda s_: k0*(r['p'](s_)/1.31e-3)**n)
    if Z is None:
        return t, lump(r['g'], r['d0'], r['b'], t, k)
    key = (r['g'], grid); _CYL.setdefault(key, Cyl(r['g'], grid))
    return t, _CYL[key].run(r['d0'], r['b'], t, Z*.015**(m-1), k, m, rtol)


def score(r, t, y, shift=None):
    """(best score, its shift, score at shift 0); shift fixed when given.  Shifts in steps of 0.05 min."""
    def sc(o):
        q = np.interp((r['w'][:, 0]+o)*60, t, y); return float(np.sqrt(np.mean((q-r['w'][:, 1])**2))/r['sw'])
    z = sc(0.)
    if shift is not None:
        return sc(shift), shift, z
    best = (9, 0)
    for o in np.arange(r['sh'][0], r['sh'][1]+1e-9, .05):
        s_ = sc(o); best = min(best, (s_, o), key=lambda q: q[0])
    return best+(z,)


def per_run(R, names, a, grid=GRID):
    """Each run with its own best shift: {name: (score, shift, score without shift)}, joint score."""
    out = {n: score(R[n], *sim(R[n], *a, grid=grid)) for n in names}
    return out, float(np.sqrt(np.mean([out[n][0]**2 for n in names])))


def common_shift(R, names, a, grid=GRID):
    """A: own shift; B1 and B3: one common shift (best sum of squares); S: -0.03 min."""
    s = {n: sim(R[n], *a, grid=grid) for n in names}
    f = lambda n, o: score(R[n], *s[n], shift=o)[0]
    oa = min(np.arange(-.25, .26, .05), key=lambda o: f('A', o))
    ob = min(np.arange(-1.2, 1.2+.01, .05), key=lambda o: f('B1', o)**2+f('B3', o)**2)
    out = {'A': score(R['A'], *s['A'], shift=oa), 'B1': score(R['B1'], *s['B1'], shift=ob), 'B3': score(R['B3'], *s['B3'], shift=ob)}
    if 'S' in names:
        out['S'] = score(R['S'], *s['S'], shift=-.03)
    return out, float(np.sqrt(np.mean([out[n][0]**2 for n in names])))


def fit(R, law, names, rule):
    _, tr, x0 = LAWS[law]; ev = per_run if rule == 'per run' else common_shift

    def cost(x):
        try:
            c = ev(R, names, tr(x))[1]
        except Exception:
            return 1.
        return c+(0 if len(x) < 2 or abs(x[-1]) < 6 or law == 'Z_k' else 1)           # barrier against runaway exponents
    q = minimize(cost, x0, method='Nelder-Mead', options=dict(
        xatol=.003, fatol=1e-5, maxfev=200, initial_simplex=np.vstack([x0]+[np.array(x0)+.5*np.eye(len(x0))[i] for i in range(len(x0))])))
    return tr(q.x), q.nfev


ALL = ('A', 'B1', 'B3', 'S')
# fits made: (fit runs, rule, laws)
FITS = [(('A', 'B1', 'B3'), 'per run', ('Z_only', 'k_const', 'Z_k')),
        (('A', 'B1', 'B3'), 'common', ('Z_only', 'k_const', 'Z_k')),
        (('A', 'B1', 'B3', 'S'), 'per run', ('Z_only', 'Z_m', 'k_const', 'k_p_n', 'Z_k_p_n')),
        (('A', 'B1', 'B3', 'S'), 'common', ('Z_only', 'Z_m', 'k_p_n', 'Z_k_p_n'))]

COLS = ['law', 'law_text', 'reading', 'shift_rule', 'fit_runs', 'Z_over_printed', 'Z_cm2_per_s', 'k_1p31e-3atm_cm_per_s', 'n_pressure',
        'm_delta_exponent', 'shift_A_min', 'shift_B1_min', 'shift_B3_min', 'shift_S_min', 'score_A', 'score_B1', 'score_B3', 'score_S',
        'noshift_score_A', 'noshift_score_B1', 'noshift_score_B3', 'noshift_score_S', 'joint_score', 'label']


def main(readings):
    rows = []
    for reading in readings:
        R = build_runs(reading)
        for names, rule, laws in FITS:
            for law in laws:
                t0 = time.time(); a, nf = fit(R, law, names, rule)
                # final scores on a finer grid, on all four runs (a run not in the fit is scored at the constants of the fit)
                out = (per_run if rule == 'per run' else common_shift)(R, ALL, a, grid=16)[0]
                joint = float(np.sqrt(np.mean([out[q][0]**2 for q in names])))
                Z, k0, n, m = a
                row = dict(law=law, law_text=LAWS[law][0], reading=reading, shift_rule=rule, fit_runs='+'.join(names),
                           Z_over_printed='' if Z is None else '%.5g' % (Z/ZP), Z_cm2_per_s='' if Z is None else '%.6g' % Z,
                           **{'k_1p31e-3atm_cm_per_s': '' if k0 is None else '%.5g' % k0},
                           n_pressure='' if k0 is None else '%.4g' % n, m_delta_exponent='' if Z is None else '%.4g' % m, joint_score='%.5f' % joint,
                           label='computed, not measured')
                for q in ('A', 'B1', 'B3', 'S'):
                    row['shift_'+q+'_min'] = '%+.2f' % out[q][1] if q in out else ''
                    row['score_'+q] = '%.5f' % out[q][0] if q in out else ''
                    row['noshift_score_'+q] = '%.5f' % out[q][2] if q in out else ''
                rows.append(row)
                print(reading, rule, '+'.join(names), law, 'joint %.4f' % joint, 'nfev', nf, '%.0f s' % (time.time()-t0), flush=True)
    with open(os.path.join(HERE, 'j72-joint-fit-constants.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main(sys.argv[1:] or ['line', 'jump'])
