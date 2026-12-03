"""Landau free energy of three coupled order parameters (Appendix A).

The order parameters are ``phi = (phi_1, phi_2, X)``: ``phi_1, phi_2`` are the
two components of an orbital order and ``X`` a lattice distortion. The
potential (Eqs. A1-A3) is::

    V = 1/2 sum_a r_a(T) phi_a^2 + u1/4 (2 phi_1 phi_2)^2 + u2/4 (phi_1^2 - phi_2^2)^2
        + ux/4 X^4 + b X^2 (phi_1^2 - phi_2^2)

with ``r_a(T) = r0 (T / Tc - 1)`` and stiffness ``1/2 sum_a r0 K_a (grad phi_a)^2``.
In the Gaussian approximation all quartic terms enter through the matrices
``U = U_d + U_off`` and ``U_fl = 3 U_d + U_off`` (Eq. A26).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["LandauModel"]


@dataclass(frozen=True)
class LandauModel:
    """Parameters of the free energy and of the relaxational dynamics.

    Defaults are the values of Figs. 5, 12 and 13 of the paper.

    Parameters
    ----------
    r0, Tc:
        Quadratic coefficient scale and critical temperature (same for all
        three order parameters).
    u1, u2, ux, b:
        Quartic couplings of Eqs. (A1)-(A3).
    K:
        Stiffness ``(K_1, K_2, K_x)``; the gradient energy is ``r0 K_a``.
    gamma:
        Relaxation rates ``(Gamma_1, Gamma_2, Gamma_x)`` of model-A dynamics.
    """

    r0: float = 15.0
    Tc: float = 0.5
    u1: float = 0.5
    u2: float = 1.0
    ux: float = 0.3
    b: float = 0.025
    K: tuple[float, float, float] = (5.0, 0.1, 1.7)
    gamma: tuple[float, float, float] = (0.35, 0.35, 0.4)
    _U: NDArray[np.float64] = field(init=False, repr=False, compare=False)
    _Ufl: NDArray[np.float64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        u_d = np.diag([self.u2, self.u2, self.ux])
        c, b2 = 2 * self.u1 - self.u2, 2 * self.b
        u_off = np.array([[0.0, c, b2], [c, 0.0, -b2], [b2, -b2, 0.0]])
        object.__setattr__(self, "_U", u_d + u_off)
        object.__setattr__(self, "_Ufl", 3 * u_d + u_off)

    # ------------------------------------------------------------ couplings
    @property
    def U(self) -> NDArray[np.float64]:
        """Couplings of the average fields, ``U = U_d + U_off``."""
        return self._U

    @property
    def U_fl(self) -> NDArray[np.float64]:
        """Couplings to the fluctuations, ``U_fl = 3 U_d + U_off``."""
        return self._Ufl

    @property
    def stiffness(self) -> NDArray[np.float64]:
        """Gradient coefficients ``K~_a = r0 K_a``."""
        return self.r0 * np.asarray(self.K, dtype=float)

    @property
    def rates(self) -> NDArray[np.float64]:
        return np.asarray(self.gamma, dtype=float)

    def r(self, T: float) -> float:
        """Quadratic coefficient ``r(T) = r0 (T / Tc - 1)``."""
        return self.r0 * (T / self.Tc - 1.0)

    # ---------------------------------------------------- Gaussian approx.
    def effective_r(self, phi: ArrayLike, n: ArrayLike, T: float) -> NDArray[np.float64]:
        """Effective quadratic coefficients ``r^eff_ab`` (Eq. A26).

        ``n`` is the 3x3 matrix of local fluctuations ``n_ab`` (Eq. A27).
        """
        phi, n = np.asarray(phi, float), np.asarray(n, float)
        reff = 2.0 * self.U_fl * n
        np.fill_diagonal(reff, self.r(T) + self.U @ phi**2 + self.U_fl @ np.diag(n))
        return reff

    def local_mass(self, phi: ArrayLike, n: ArrayLike, T: float) -> NDArray[np.float64]:
        """``M_ab(k) - K~_a k^2 delta_ab = r^eff_ab + 2 U_ab phi_a phi_b`` (Eq. A32)."""
        phi = np.asarray(phi, float)
        return self.effective_r(phi, n, T) + 2.0 * self.U * np.outer(phi, phi)

    def potential(self, phi: ArrayLike, T: float) -> float:
        """Landau potential ``V(phi_1, phi_2, X)`` of Eqs. (A1)-(A3)."""
        p1, p2, x = np.asarray(phi, float)
        return float(
            0.5 * self.r(T) * (p1**2 + p2**2 + x**2)
            + self.u1 * (p1 * p2) ** 2
            + 0.25 * self.u2 * (p1**2 - p2**2) ** 2
            + 0.25 * self.ux * x**4
            + self.b * x**2 * (p1**2 - p2**2)
        )

    # ----------------------------------------------- reference states
    def mean_field_minimum(self, T: float = 0.0) -> NDArray[np.float64]:
        """Minimum of ``V`` with all three order parameters nonzero.

        Without fluctuations ``r^eff_aa = 0`` for every ``a``, a linear system
        in ``(phi_1^2, phi_2^2, X^2)``. Returns the solution with positive
        components (the equilibrium state of Fig. 12 at ``T = 0``).
        """
        squares = np.linalg.solve(self.U, -self.r(T) * np.ones(3))
        if np.any(squares <= 0):
            raise ValueError(f"no ordered minimum with all components nonzero at T = {T}")
        return np.sqrt(squares)

    def hidden_state(self, T: float = 0.0) -> tuple[NDArray[np.float64], float]:
        """Fixed point of the simplified dynamics (Appendix C).

        ``phi_2 = 0`` and all fluctuations vanish except ``n_22``; the
        conditions ``r^eff_11 = r^eff_22 = r^eff_xx = 0`` are linear in
        ``(phi_1^2, n_22, X^2)``. Returns ``((phi_1, 0, X), n_22)``.
        """
        U, Ufl = self.U, self.U_fl
        A = np.array(
            [
                [U[0, 0], Ufl[0, 1], U[0, 2]],
                [U[1, 0], Ufl[1, 1], U[1, 2]],
                [U[2, 0], Ufl[2, 1], U[2, 2]],
            ]
        )
        p1sq, n22, xsq = np.linalg.solve(A, -self.r(T) * np.ones(3))
        return np.array([np.sqrt(p1sq), 0.0, np.sqrt(xsq)]), float(n22)
