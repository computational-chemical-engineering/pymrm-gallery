"""Finite-volume Stefan tube for page A4.8 (Carty and Schrodt, ternary acetone-methanol-air).

Steady Maxwell-Stefan diffusion of two vapours through stagnant air in a tube of constant
cross-section, ``N_3 = 0``, constant ``T`` and ``P`` (so ``c_t`` and the pair diffusivities are
constant). The two vapour fractions sit at the cell centres of a uniform grid, both ends are
Dirichlet. At every face

- the diffusion fluxes are ``(J) = -c_t [B]^-1 (grad x)`` with ``[B]`` of the face composition
  (:func:`ms_b_matrix`, the Maxwell-Stefan matrix, as on page A4.9);
- air is stagnant, so the diffusion-induced convection follows from ``J_3 + x_3 N_t = 0``:
  ``N_t = (J_1 + J_2) / x_3`` (the Stefan bootstrap);
- the molar fluxes are ``N_i = J_i + x_i N_t`` and the cell balance is ``div N = 0``.

``newton`` solves the cell balances with ``NumJac``. Every defect the page's break table injects
enters through an argument of :class:`StefanTube` or of :func:`ladder`.
"""
import numpy as np
from pymrm import construct_grad, construct_div, NumJac, newton

NEWTON_TOL = 1e-12   # newton step tolerance; the unknowns are mole fractions, order one


def inv_matrix(d_ms, inv_d12=None):
    """Matrix of ``1/D_ij`` with a zero diagonal; ``inv_d12`` replaces ``1/D_12`` (0: no friction)."""
    d = np.asarray(d_ms, dtype=float)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    if inv_d12 is not None:
        inv[0, 1] = inv[1, 0] = inv_d12
    return inv


def ms_b_matrix(x_ind, inv):
    """Maxwell-Stefan matrix ``[B]`` of the independent fractions of a ternary mixture.

    Parameters
    ----------
    x_ind : ndarray, shape (..., 2)
        Mole fractions of species 1 and 2; species 3 closes the sum.
    inv : ndarray, shape (3, 3)
        ``1/D_ij`` (:func:`inv_matrix`).

    Returns
    -------
    ndarray, shape (..., 2, 2)
        ``B_ii = x_i/D_i3 + sum_{k != i} x_k/D_ik`` (all three species) and
        ``B_ij = -x_i (1/D_ij - 1/D_i3)``.
    """
    x = np.concatenate([x_ind, 1.0 - x_ind.sum(axis=-1, keepdims=True)], axis=-1)
    b = np.zeros(x_ind.shape[:-1] + (2, 2))
    for i in range(2):
        b[..., i, i] = x[..., i] * inv[i, 2] + sum(x[..., k] * inv[i, k] for k in range(3) if k != i)
        for j in range(2):
            if j != i:
                b[..., i, j] = -x[..., i] * (inv[i, j] - inv[i, 2])
    return b


class StefanTube:
    """Steady ternary Stefan tube, finite volumes with ``construct_grad``/``construct_div``.

    Parameters
    ----------
    d_ms : ndarray, shape (3, 3)
        Symmetric Maxwell-Stefan pair diffusivities [m2/s].
    length, c_t : float
        Diffusion path [m] and total molar concentration [mol/m3].
    y0, yd : ndarray, shape (2,)
        Acetone and methanol fractions at ``z = 0`` (interface) and ``z = length`` (top).
    n_z : int
        Cells.
    inv_d12 : float, optional
        Replaces ``1/D_12``; 0 removes the acetone-methanol friction.
    bootstrap : bool, optional
        Include the diffusion-induced convection ``N_t = (J_1 + J_2)/x_3``; ``False`` (an injected
        defect) takes ``N_t = 0``.
    face : {"mean", "upwind"}, optional
        Composition at which ``[B]`` is evaluated on an interior face: the mean of the two cells
        (second order), or the cell below (an injected defect, first order).
    boundary_face : {"bc", "cell"}, optional
        Composition at which ``[B]`` is evaluated on the two end faces: the boundary value, or the
        adjacent cell (an injected defect, first order).
    tol : float, optional
        ``newton`` step tolerance.
    permc_spec : str, optional
        Column ordering of the sparse factorisation (``None``: the default).
    """

    # codehealth: allow params -- physical inputs of one tube (properties, end compositions, grid) and four numerical switches
    def __init__(self, d_ms, length, c_t, y0, yd, n_z=40, inv_d12=None, bootstrap=True,
                 face="mean", boundary_face="bc", tol=NEWTON_TOL, permc_spec=None):
        self.inv = inv_matrix(d_ms, inv_d12)
        self.length, self.c_t = length, c_t
        self.y0, self.yd = np.asarray(y0, float), np.asarray(yd, float)
        self.n_z, self.bootstrap, self.face, self.boundary_face = n_z, bootstrap, face, boundary_face
        self.tol, self.permc_spec = tol, permc_spec
        self.shape = (n_z, 2)                          # space first, species last
        self.z_f = np.linspace(0.0, length, n_z + 1)
        self.z_c = 0.5 * (self.z_f[:-1] + self.z_f[1:])
        # Outward normal, a dx/dn + b x = d. Both ends are Dirichlet on the vapour fractions:
        # z = 0: x = y0 (the interface), z = length: x = yd (the top, swept clean).
        bc = ({"a": 0.0, "b": 1.0, "d": self.y0}, {"a": 0.0, "b": 1.0, "d": self.yd})
        self.grad, self.grad_bc = construct_grad(self.shape, self.z_f, self.z_c, bc, axis=0)
        self.div = construct_div(self.shape, self.z_f, nu=0, axis=0)    # nu = 0: Cartesian tube
        # div N(x) reads the cell and both neighbours through the face compositions: a [-1, 0, 1]
        # stencil on the spatial axis, the two species coupled in full at each point.
        self.numjac = NumJac(self.shape, axes_diagonals=[0], axes_blocks=[-1])

    def face_values(self, x):
        """Composition at every face, shape (n_z + 1, 2): the ``[B]`` evaluation points."""
        xf = np.empty((self.n_z + 1, 2))
        xf[1:-1] = 0.5 * (x[:-1] + x[1:]) if self.face == "mean" else x[:-1]
        xf[0], xf[-1] = (self.y0, self.yd) if self.boundary_face == "bc" else (x[0], x[-1])
        return xf

    def flux(self, x):
        """Molar fluxes ``N`` at all faces [mol/(m2 s)], shape (n_z + 1, 2).

        Parameters
        ----------
        x : ndarray, shape (n_z, 2)
            Acetone and methanol fractions in the cells.
        """
        gx = (self.grad @ x.reshape((-1, 1)) + self.grad_bc).reshape(self.n_z + 1, 2)
        xf = self.face_values(x)
        j = -self.c_t * np.linalg.solve(ms_b_matrix(xf, self.inv), gx[..., None])[..., 0]
        if not self.bootstrap:
            return j
        x3 = 1.0 - xf.sum(axis=1, keepdims=True)
        return j + xf * (j.sum(axis=1, keepdims=True) / x3)       # N_t = (J1 + J2)/x3 at the face

    def initial_profile(self):
        """Linear profile between the end compositions, shape (n_z, 2)."""
        s = (self.z_c / self.length)[:, None]
        return self.y0 + s * (self.yd - self.y0)

    def solve(self, x_init=None, maxfev=40, check=True):
        """Cell fractions with ``div N = 0``.

        Parameters
        ----------
        x_init : ndarray, shape (n_z, 2), optional
            Initial guess; the linear profile when omitted.
        maxfev : int, optional
            Newton iterations allowed.
        check : bool, optional
            Raise when ``newton`` does not report success.
        """
        if x_init is None:
            x_init = self.initial_profile()

        def residual(x):
            g, jac = self.numjac(
                lambda xx: (self.div @ self.flux(xx).reshape((-1, 1))).reshape(self.shape),
                x.reshape(self.shape))
            return g.reshape((-1, 1)), jac

        kw = {"lin_solver_kwargs": {"permc_spec": self.permc_spec}} if self.permc_spec else {}
        res = newton(residual, x_init.reshape((-1, 1)), maxfev=maxfev, tol=self.tol,
                     stagnation=True, **kw)
        if check and not res.success:
            raise RuntimeError(f"stefan tube newton failed: {res.message}")
        return res.x.reshape(self.shape)

    def flux_nonuniformity(self, x):
        """Largest deviation of the face fluxes from their mean over the largest flux [-]."""
        n = self.flux(x)
        return float(np.max(np.abs(n - n.mean(axis=0))) / np.max(np.abs(n)))


def ladder(make_tube, ns):
    """Solve on every grid of ``ns``; returns ``dict`` of arrays over the grids.

    Parameters
    ----------
    make_tube : callable
        ``make_tube(n_z) -> StefanTube``.
    ns : sequence of int
        Cell counts (even, so that a face lies at ``z = length / 2``).

    Returns
    -------
    dict
        ``n1``, ``n2``: the fluxes at the ``z = 0`` face; ``xf1``, ``xf2``: the face composition at
        ``z = length / 2``; ``nonuniformity``: the flux non-uniformity of each solve.
    """
    out = {k: [] for k in ("n1", "n2", "xf1", "xf2", "nonuniformity")}
    for n in ns:
        tube = make_tube(n)
        x = tube.solve()
        nf = tube.flux(x)
        xf = tube.face_values(x)
        out["n1"].append(nf[0, 0])
        out["n2"].append(nf[0, 1])
        out["xf1"].append(xf[n // 2, 0])
        out["xf2"].append(xf[n // 2, 1])
        out["nonuniformity"].append(tube.flux_nonuniformity(x))
    return {k: np.array(v) for k, v in out.items()}
