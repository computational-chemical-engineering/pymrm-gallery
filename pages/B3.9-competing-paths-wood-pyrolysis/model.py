"""Batch pyrolysis model of page B3.9: competing first-order paths under a heat-up and a hold.

One sample under kinetic control (one uniform temperature ``T(t)``, no transport, no secondary reactions).
Two schemes, both linear in the mass fractions, ``dy/dt = K(T(t)) y``:

* one-component (Di Blasi 2008, Fig. 1 and Table 1): ``y = (Y, Y_C, Y_L, Y_G)``, ``dY/dt = -(kC + kL + kG) Y``,
  ``dY_i/dt = k_i Y``;
* the Table 2 chain: ``y = (C, A, char, tar, gas)``, ``dC/dt = -k1 C``, ``dA/dt = k1 C - (k2 + k3) A``,
  ``d char/dt = nu k3 A``, ``d tar/dt = k2 A``, ``d gas/dt = (1 - nu) k3 A``.

Many samples (sets, components, heating rates) are marched together as one block-diagonal system. The
temperature history of every block is ``T = T0 + beta t`` up to ``TF`` and a hold at ``TF``; the time grid
(M6 of the page) is N uniform ramp steps (uniform in T, so every block shares the ramp temperatures), N steps
of hold stage 1 over ``hold_efolds / k_max(TF)`` and N steps of hold stage 2 up to ``hold_efolds / k_min(TF)``
(zero length when ``k_min = k_max``). Each step is the theta-method (Crank-Nicolson at theta = 1/2)

    y_new - y_old - h [theta K(T_new) y_new + (1 - theta) K(T_old) y_old] = 0,

solved with ``pymrm.newton`` and the analytic Jacobian ``I - theta h K(T_new)``; the step is linear, so newton
converges in its first iteration and confirms in the second. ``success`` is checked at every step. Mass
fractions run from 1 down to underflow in slow runs, so the default ``backward_tol`` is kept (pitfall P7).

The defect arguments (``theta``, ``gas_nu_defect``) default to the model and exist for the page's break table.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from pymrm import BlockLayout, newton


def one_component_block(paths_, beta, T0, TF, hold_efolds=30.0, gas_yield=1.0):
    """Block of one Table 1 set: ``paths_`` = {"C", "L", "G": [A, E]} (A 1/s, E kJ/mol).

    ``gas_yield`` (break table only) is the mass of gas formed per mass of solid on the gas path (1 in the model).
    """
    reac = [(paths_[p][0], paths_[p][1], 0, 1 + j, gas_yield if p == "G" else 1.0) for j, p in enumerate("CLG")]
    return dict(n=4, y0=[1.0, 0.0, 0.0, 0.0], reac=reac, decay=[[0, 1, 2]],  # one decay rate k = kC + kL + kG
                beta=beta, T0=T0, TF=TF, hold_efolds=hold_efolds, out=dict(Y=0, C=1, L=2, G=3))


def chain_block(chain, beta, T0, TF, hold_efolds=30.0, k1_inf=False, gas_nu_defect=False):
    """Block of one Table 2 component; ``k1_inf`` starts from ``A(0) = 1`` (the k1 -> inf limit).

    ``gas_nu_defect`` (break table only) gives the gas path ``nu k3`` instead of ``(1 - nu) k3``.
    """
    nu = chain["nu"]
    k1, k2, k3 = chain["k1"], chain["k2"], chain["k3"]
    gas = nu if gas_nu_defect else 1.0 - nu
    # (A, E, from, to, yield): a reaction removes 1 of `from` and adds `yield` of `to`; the k3 path is split
    # into its char and gas parts with the removal booked once (yield to char nu, to gas 1 - nu).
    reac = [(k1[0], k1[1], 0, 1, 1.0), (k2[0], k2[1], 1, 3, 1.0),
            (k3[0], k3[1], 1, 2, nu), (k3[0], k3[1], 1, 4, gas, False)]
    y0 = [0.0, 1.0, 0.0, 0.0, 0.0] if k1_inf else [1.0, 0.0, 0.0, 0.0, 0.0]
    decay = [[1, 2]] if k1_inf else [[0], [1, 2]]       # reaction indices whose rates sum to each decay rate
    return dict(n=5, y0=y0, reac=reac, decay=decay, beta=beta, T0=T0, TF=TF, hold_efolds=hold_efolds,
                out=dict(C=0, A=1, char=2, tar=3, gas=4))


class BatchMarch:
    """Block-diagonal Crank-Nicolson march of many samples (see the module docstring).

    Parameters
    ----------
    blocks : list of dict
        From :func:`one_component_block` and :func:`chain_block`.
    R : float
        Gas constant, J/(mol K).
    """

    def __init__(self, blocks, R):
        self.blocks, self.R = blocks, float(R)
        names = [f"block{ib}" for ib in range(len(blocks))]
        # one domain per block, region-major: BlockLayout derives every offset from the concatenation
        self.layout = BlockLayout({nm: (b["n"],) for nm, b in zip(names, blocks)}, axis=None)
        self.n = self.layout.size
        self.offsets = np.array([int(self.layout.index(nm)[0]) for nm in names] + [self.n])
        A, a, rows, cols, sign, blk, local = [], [], [], [], [], [], []
        for ib, (b, nm) in enumerate(zip(blocks, names)):
            o, L = self.offsets[ib], np.eye(b["n"])
            for r in b["reac"]:
                Ar, Er, i, j, yld = r[:5]
                remove = r[5] if len(r) > 5 else True
                # entries of K: -k at (i, i) when the reaction removes from i, +yield k at (j, i)
                for ii, jj, sg in ([(i, i, -1.0)] if remove else []) + [(j, i, yld)]:
                    A.append(Ar), a.append(Er * 1e3 / self.R), rows.append(o + ii), cols.append(o + jj)
                    sign.append(sg), blk.append(ib)
                    L[ii, jj] = 1.0
            local.append((sp.csc_array(L), nm, nm))
        self.A, self.a, self.sign, self.eblk = map(np.asarray, (A, a, sign, blk))
        # the sparsity pattern of K is constant: assemble it once (CSC, with the full diagonal so that the step
        # Jacobian I - theta h K shares it), then fill its data at each step
        pattern = self.layout.assemble(local)
        self.indices, self.indptr = pattern.indices.copy(), pattern.indptr.copy()
        # map every entry onto its position in the CSC data (entries at one position add)
        pos = {}
        for p in range(self.n):
            for q in range(self.indptr[p], self.indptr[p + 1]):
                pos[(int(self.indices[q]), p)] = q
        self.slot = np.array([pos[(r, c)] for r, c in zip(rows, cols)])
        self.nnz = len(self.indices)
        self.eye_data = np.zeros(self.nnz)
        self.eye_data[[pos[(i, i)] for i in range(self.n)]] = 1.0
        self.block_of = np.repeat(np.arange(len(blocks)), [b["n"] for b in blocks])

    def block_sums(self, y):
        """Sum of the unknowns of every block (1 when mass is conserved)."""
        return np.add.reduceat(y, self.offsets[:-1])

    def K_data(self, T_blocks):
        """The CSC data of K(T) on the constant pattern; ``T_blocks`` is the temperature of every block."""
        k = self.A * np.exp(-self.a / T_blocks[self.eblk]) * self.sign
        return np.bincount(self.slot, weights=k, minlength=self.nnz)

    def K(self, T_blocks):
        """K(T) as a CSC matrix."""
        return self._csc(self.K_data(T_blocks))

    def _csc(self, data):
        return sp.csc_array((data, self.indices, self.indptr), shape=(self.n, self.n))

    def _hold_lengths(self):
        """Hold stage lengths per block: hold_efolds / k_max and (hold_efolds / k_min - hold_efolds / k_max).

        ``k_max`` and ``k_min`` are the largest and smallest decay rate at the hold temperature: k for a Table 1
        set; k1 and k2 + k3 for a Table 2 component (k2 + k3 alone in the k1 -> inf limit).
        """
        L1, L2 = [], []
        for b in self.blocks:
            ks = [sum(b["reac"][i][0] * np.exp(-b["reac"][i][1] * 1e3 / (self.R * b["TF"])) for i in grp)
                  for grp in b["decay"]]
            L1.append(b["hold_efolds"] / max(ks))
            L2.append(b["hold_efolds"] / min(ks) - b["hold_efolds"] / max(ks))
        return np.array(L1), np.array(L2)

    def march(self, N, theta=0.5):
        """March every block over the ramp and the two hold stages with N steps each.

        Returns
        -------
        dict
            ``y`` (final state per unknown), ``companion`` (largest ``|sum y - 1|`` of each block over every
            step), ``steps`` (3 N) and ``newton_iterations`` (largest per step).
        """
        nb = len(self.blocks)
        T0 = np.array([b["T0"] for b in self.blocks])
        TF = np.array([b["TF"] for b in self.blocks])
        beta = np.array([b["beta"] for b in self.blocks])
        t_ramp = np.where(np.isfinite(beta), (TF - T0) / beta, 0.0)
        L1, L2 = self._hold_lengths()
        y = np.concatenate([np.asarray(b["y0"], dtype=float) for b in self.blocks])
        comp = np.zeros(nb)
        nit = 0
        stages = [(t_ramp / N, lambda m: T0 + (TF - T0) * m / N), (L1 / N, lambda m: TF), (L2 / N, lambda m: TF)]
        T_old = T0.astype(float).copy()
        K_old = self.K(T_old)
        for h_b, T_of in stages:
            h = h_b[self.block_of]
            h_data = h[self.indices]                 # step of the row of every stored entry
            for m in range(1, N + 1):
                T_new = np.broadcast_to(np.asarray(T_of(m), dtype=float), (nb,)).copy()
                kd = self.K_data(T_new)
                K_new = self._csc(kd)
                rhs_old = y + (1.0 - theta) * h * (K_old @ y)
                jac = self._csc(self.eye_data - theta * h_data * kd)     # I - theta h K, CSC on the same pattern

                def residual(z, rhs_old=rhs_old, K_new=K_new, jac=jac):
                    return z - rhs_old - theta * h * (K_new @ z), jac

                res = newton(residual, y, tol=1e-15, rtol=1e-13, maxfev=10)
                if not res.success:
                    raise RuntimeError(f"newton failed at step {m}: {res.message}")
                nit = max(nit, int(res.nit))
                y = res.x
                comp = np.maximum(comp, np.abs(self.block_sums(y) - 1.0))
                K_old = K_new
        return dict(y=y, companion=comp, steps=3 * N, newton_iterations=nit)

    def value(self, y, ib, name):
        """The unknown ``name`` of block ``ib`` from a final state ``y``."""
        return float(y[self.offsets[ib] + self.blocks[ib]["out"][name]])
