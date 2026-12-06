"""Finite-volume plug-flow model of the fitted power law for page C1.5.

A constant-volume batch reactor is a plug-flow reactor with the residence time ``tau`` as the axis:
``d(v C)/d tau + k C^n = 0`` with ``v = 1``, inlet ``C = C_A0`` and a convection-only outlet. The unknowns are
the cell values of ``C`` on a uniform grid of ``n_tau`` cells over ``[0, tau_end]``, shape ``(n_tau, 1)``.

``construct_convflux_upwind`` takes the face value from the cell upstream, so cell ``i`` solves
``C_i + dtau k C_i^n = C_(i-1)``: backward Euler in ``tau``. Cell ``i`` therefore holds the value at its
downstream face, ``tau = (i + 1) dtau``; face ``j`` carries ``C(tau = j dtau)``. The inlet and outlet face values are read with
``compute_boundary_values`` under the same ``bc``, never from the cells.
"""
import numpy as np
from pymrm import (NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, newton)
from pymrm.checks import residual_check

NEWTON_TOL = 1e-12   # newton step tolerance; the unknowns are concentrations of order one


class PlugFlow:
    """Upwind finite-volume plug flow with an n-th order sink, solved by ``newton``.

    Parameters
    ----------
    k : float
        Rate constant [L^(n-1) mol^(1-n) s^-1].
    order : float
        Reaction order ``n`` [-].
    c_in : float
        Inlet (initial) concentration [mol/L].
    tau_end : float
        Residence time of the outlet [s].
    n_tau : int
        Cells.
    tol : float, optional
        ``newton`` step tolerance.
    permc_spec : str, optional
        Column ordering of the sparse factorisation (``None``: the default).
    """

    # codehealth: allow params -- three physical inputs of one reactor and two solver switches
    def __init__(self, k, order, c_in, tau_end, n_tau, tol=NEWTON_TOL, permc_spec=None):
        self.k, self.order, self.c_in, self.tau_end, self.n_tau = k, order, c_in, tau_end, n_tau
        self.tol, self.permc_spec = tol, permc_spec
        self.shape = (n_tau, 1)                         # axis first, one field
        self.x_f = np.linspace(0.0, tau_end, n_tau + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        # Outward normal, a dC/dn + b C = d. Inlet face (left): C = c_in, so a = 0, b = 1, d = c_in.
        # Outlet face (right): convection only, the face carries the adjacent cell value.
        self.bc = ({"a": 0.0, "b": 1.0, "d": c_in}, {"outflow": True})
        self.conv, self.conv_bc = construct_convflux_upwind(self.shape, self.x_f, self.x_c, self.bc, v=1.0, axis=0)
        self.div = construct_div(self.shape, self.x_f, nu=0, axis=0)    # nu = 0: Cartesian axis
        # The residual of a cell reads itself and its upstream neighbour: a [-1, 0, 1] stencil on the axis.
        self.numjac = NumJac(self.shape, axes_diagonals=[0], axes_blocks=[-1])

    def residual(self, c):
        """``div(conv flux) + k C^n`` and its Jacobian for ``c`` of shape ``(n_tau, 1)`` (flattened by newton)."""
        def fun(cc):
            cc = cc.reshape(self.shape)
            flux = self.conv @ cc.reshape((-1, 1)) + self.conv_bc
            return (self.div @ flux).reshape(self.shape) + self.k * cc ** self.order
        g, jac = self.numjac(fun, c.reshape(self.shape))
        return g.reshape((-1, 1)), jac

    def solve(self, maxfev=40, check=True, c_start=None):
        """Cell concentrations, shape ``(n_tau, 1)``; raises when ``newton`` does not report success.

        Parameters
        ----------
        maxfev : int, optional
            Newton iterations allowed.
        check : bool, optional
            Raise when ``newton`` does not report success (``False`` for a break-table row that limits ``maxfev``).
        c_start : float, optional
            Uniform starting guess; ``c_in`` when omitted.
        """
        c0 = np.full((self.n_tau, 1), float(self.c_in if c_start is None else c_start))
        kw = {"lin_solver_kwargs": {"permc_spec": self.permc_spec}} if self.permc_spec else {}
        res = newton(self.residual, c0, maxfev=maxfev, tol=self.tol, stagnation=True, **kw)
        if check and not res.success:
            raise RuntimeError(f"plug-flow newton failed: {res.message}")
        self.last_residual = residual_check(self.residual, res.x)
        return res.x.reshape(self.shape)

    def faces(self, c, shift=0):
        """Concentration at every face, shape ``(n_tau + 1,)``: face ``j`` is ``tau = j dtau``.

        The inlet and outlet faces come from ``compute_boundary_values`` with the model's ``bc``; an interior
        face carries the value of the cell upstream of it. ``shift`` reads every face that many faces upstream
        (an injected defect).
        """
        c_in_f, _, c_out_f, _ = compute_boundary_values(c, self.x_f, self.x_c, self.bc, axis=0)
        f = np.concatenate([np.ravel(c_in_f), c.ravel()[:-1], np.ravel(c_out_f)])
        return f if shift == 0 else np.concatenate([np.full(shift, f[0]), f[:-shift]])


# codehealth: allow params -- the physical inputs of one reactor, the grid ladder and a defect switch
def ladder(ns, k, order, c_in, tau_end, shift=0, **kw):
    """Solve on every grid of ``ns``; returns a list of ``faces`` arrays (one per grid).

    Parameters
    ----------
    ns : sequence of int
        Cell counts, each a multiple of 15 so that the printed times (multiples of 20 s) are faces.
    shift : int, optional
        Faces to read upstream (an injected defect).
    **kw
        Passed to :class:`PlugFlow` (``tol``, ``permc_spec``).
    """
    out = []
    for n in ns:
        m = PlugFlow(k, order, c_in, tau_end, n, **kw)
        out.append(m.faces(m.solve(), shift))
    return out
