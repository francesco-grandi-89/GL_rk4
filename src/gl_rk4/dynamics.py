"""Time-dependent Gaussian dynamics of the order parameters (Eqs. A30-A31).

The state is the average field ``phi = (phi_1, phi_2, X)`` and the equal-time
correlation matrix ``D_ab(k)`` on a radial momentum grid. With
``M(k) = r^eff + 2 U phi phi^T + diag(K~) k^2`` (Eq. A32)::

    d phi / dt = -Gamma r^eff phi                                   (A30)
    d D / dt   = 2 Gamma T - Gamma M D - D M Gamma                  (A31)

where ``Gamma = diag(Gamma_1, Gamma_2, Gamma_x)``; the local fluctuations are
``n_ab = int d^dk / (2 pi)^d D_ab(k)`` (Eq. A27).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import gamma as gamma_function

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import simpson

from .model import LandauModel

__all__ = ["MomentumGrid", "TemperatureQuench", "State", "GaussianDynamics"]


# ---------------------------------------------------------------- k grid
@dataclass(frozen=True)
class MomentumGrid:
    """Radial momentum grid ``0 < k < cutoff`` for isotropic correlations.

    ``weights @ f(k)`` approximates ``int d^dk / (2 pi)^d f(|k|)`` with
    Simpson's rule (midpoint grid, as in the original code).
    """

    n_k: int = 1000
    cutoff: float = 2 * np.pi
    dim: int = 3

    @property
    def k(self) -> NDArray[np.float64]:
        dk = self.cutoff / self.n_k
        return dk * (np.arange(self.n_k) + 0.5)

    @property
    def weights(self) -> NDArray[np.float64]:
        k = self.k
        simpson_w = simpson(np.eye(self.n_k), x=k, axis=1)
        sphere = 2 * np.pi ** (self.dim / 2) / gamma_function(self.dim / 2)  # area of S^{d-1}
        return simpson_w * sphere * k ** (self.dim - 1) / (2 * np.pi) ** self.dim


# ------------------------------------------------------------ temperature
@dataclass(frozen=True)
class TemperatureQuench:
    """``T(t) = Ti + (Tq - Ti) theta(t - tq) exp(-(t - tq) / tau)`` (Eq. A8)."""

    Ti: float = 0.025
    Tq: float = 4.0
    tau: float = 0.3
    tq: float = 0.0

    def __call__(self, t: float) -> float:
        if t < self.tq:
            return self.Ti
        return self.Ti + (self.Tq - self.Ti) * np.exp(-(t - self.tq) / self.tau)


# ------------------------------------------------------------------ state
@dataclass(frozen=True)
class State:
    """Average fields ``phi`` (3,) and correlation functions ``D`` (n_k, 3, 3) at time ``t``."""

    t: float
    phi: NDArray[np.float64]
    D: NDArray[np.float64]

    def to_vector(self) -> NDArray[np.float64]:
        return np.concatenate([self.phi, self.D.ravel()])

    @classmethod
    def from_vector(cls, t: float, y: NDArray[np.float64]) -> State:
        return cls(t, y[:3].copy(), y[3:].reshape(-1, 3, 3).copy())

    def save(self, path: str, **metadata) -> None:
        """Save a restart file (``.npz``)."""
        np.savez(path, t=self.t, phi=self.phi, D=self.D, **metadata)

    @classmethod
    def load(cls, path: str) -> State:
        data = np.load(path)
        return cls(float(data["t"]), data["phi"], data["D"])

    @property
    def amplitude(self) -> float:
        return float(np.hypot(self.phi[0], self.phi[1]))

    @property
    def phase(self) -> float:
        return float(np.arctan2(self.phi[1], self.phi[0]))


# --------------------------------------------------------------- dynamics
class GaussianDynamics:
    """Right-hand side of Eqs. (A30)-(A31) and time integration.

    Parameters
    ----------
    model:
        Free energy and relaxation rates.
    temperature:
        ``T(t)``, e.g. a :class:`TemperatureQuench` or a constant.
    grid:
        Momentum grid for ``D(k)``.
    fluctuation_feedback:
        If False the fluctuations do not act back on the average fields
        (dashed curves of Fig. 1 of the Supplemental Material).
    """

    def __init__(
        self,
        model: LandauModel,
        temperature: Callable[[float], float] | float,
        grid: MomentumGrid | None = None,
        fluctuation_feedback: bool = True,
    ) -> None:
        self.model = model
        self.temperature = temperature if callable(temperature) else (lambda t, T=float(temperature): T)
        self.grid = grid or MomentumGrid()
        self.feedback = fluctuation_feedback
        self._k2K = self.grid.k[:, None, None] ** 2 * np.diag(model.stiffness)[None]  # K~ k^2
        self._w = self.grid.weights
        self._g = model.rates

    # ------------------------------------------------------------ physics
    def fluctuations(self, D: NDArray[np.float64]) -> NDArray[np.float64]:
        """Local fluctuations ``n_ab`` (Eq. A27)."""
        return np.tensordot(self._w, D, axes=(0, 0))

    def mass_matrix(self, phi: NDArray, n: NDArray, T: float) -> NDArray[np.float64]:
        """``M_ab(k)`` of Eq. (A32), shape ``(n_k, 3, 3)``."""
        return self.model.local_mass(phi, n, T)[None] + self._k2K

    def derivatives(self, t: float, phi: NDArray, D: NDArray) -> tuple[NDArray, NDArray]:
        T = self.temperature(t)
        n = self.fluctuations(D)
        n_feedback = n if self.feedback else np.zeros_like(n)
        reff = self.model.effective_r(phi, n_feedback, T)
        dphi = -self._g * (reff @ phi)
        gMD = self._g[:, None] * (self.mass_matrix(phi, n_feedback, T) @ D)
        dD = -gMD - np.swapaxes(gMD, 1, 2)
        dD[:, np.arange(3), np.arange(3)] += 2.0 * self._g * T
        return dphi, dD

    def rhs(self, t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Flattened right-hand side, for generic ODE solvers."""
        dphi, dD = self.derivatives(t, y[:3], y[3:].reshape(-1, 3, 3))
        return np.concatenate([dphi, dD.ravel()])

    def max_stable_dt(self) -> float:
        """Rough RK4 stability bound set by the stiffest mode ``2 Gamma K~ k_max^2``."""
        lam = 2 * np.max(self._g * self.model.stiffness) * self.grid.k[-1] ** 2
        return 2.7 / lam

    # ------------------------------------------------------------ states
    def equilibrium(self, T: float, phi0: ArrayLike | None = None, t_relax: float = 5.0, dt: float = 5e-4) -> State:
        """Equilibrium state at constant temperature ``T``.

        Starts from the mean-field minimum without fluctuations and relaxes
        the full dynamics at fixed ``T``. The returned state has ``t = 0``.
        """
        phi0 = self.model.mean_field_minimum(T) if phi0 is None else np.asarray(phi0, float)
        relax = GaussianDynamics(self.model, T, self.grid, self.feedback)
        start = State(-t_relax, phi0, np.zeros((self.grid.n_k, 3, 3)))
        final, _ = relax.run(start, 0.0, dt=dt, record_every=None)
        return replace(final, t=0.0)

    # ------------------------------------------------------------ integration
    def run(
        self,
        state: State,
        t_end: float,
        dt: float = 5e-4,
        record_every: float | None = 0.01,
        snapshots: ArrayLike = (),
    ) -> tuple[State, Trajectory]:
        """Fourth-order Runge-Kutta integration from ``state`` to ``t_end``.

        Records ``phi`` and ``n`` every ``record_every`` (None: only the final
        state) and the full ``D(k)`` at the requested ``snapshots`` times.
        """
        if dt > self.max_stable_dt():
            raise ValueError(f"dt = {dt} exceeds the RK4 stability bound {self.max_stable_dt():.2e}")
        n_steps = int(round((t_end - state.t) / dt))
        every = None if record_every is None else max(1, int(round(record_every / dt)))
        snap_steps = {int(round((s - state.t) / dt)): s for s in np.atleast_1d(snapshots)}
        traj = Trajectory.empty()
        y, t = state.to_vector(), state.t
        for step in range(n_steps + 1):
            if every is not None and step % every == 0 or step == n_steps:
                traj.append(t, y[:3], self.fluctuations(y[3:].reshape(-1, 3, 3)))
            if step in snap_steps:
                traj.snapshots[snap_steps[step]] = y[3:].reshape(-1, 3, 3).copy()
            if step == n_steps:
                break
            y = rk4_step(self.rhs, t, y, dt)
            t = state.t + (step + 1) * dt
        return State.from_vector(t, y), traj.finalize()


def rk4_step(f: Callable[[float, NDArray], NDArray], t: float, y: NDArray, dt: float) -> NDArray:
    """One classical Runge-Kutta step for ``dy/dt = f(t, y)``."""
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


# ------------------------------------------------------------ trajectory
@dataclass
class Trajectory:
    """Time series of the average fields and of the local fluctuations."""

    t: NDArray[np.float64]
    phi: NDArray[np.float64]  # (n_t, 3)
    n: NDArray[np.float64]  # (n_t, 3, 3)
    snapshots: dict[float, NDArray[np.float64]]

    @classmethod
    def empty(cls) -> Trajectory:
        return cls([], [], [], {})  # type: ignore[arg-type]

    def append(self, t: float, phi: NDArray, n: NDArray) -> None:
        self.t.append(t)  # type: ignore[union-attr]
        self.phi.append(phi.copy())  # type: ignore[union-attr]
        self.n.append(n)  # type: ignore[union-attr]

    def finalize(self) -> Trajectory:
        self.t, self.phi, self.n = np.asarray(self.t), np.asarray(self.phi), np.asarray(self.n)
        return self

    @property
    def amplitude(self) -> NDArray[np.float64]:
        """``R = sqrt(phi_1^2 + phi_2^2)``."""
        return np.hypot(self.phi[:, 0], self.phi[:, 1])

    @property
    def phase(self) -> NDArray[np.float64]:
        """``varphi = atan2(phi_2, phi_1)``."""
        return np.arctan2(self.phi[:, 1], self.phi[:, 0])

    @property
    def X(self) -> NDArray[np.float64]:
        return self.phi[:, 2]

    def at(self, t: float) -> int:
        return int(np.argmin(np.abs(self.t - t)))

    def save(self, path: str) -> None:
        snaps = {f"D_t{t:.3f}": D for t, D in self.snapshots.items()}
        np.savez_compressed(path, t=self.t, phi=self.phi, n=self.n, **snaps)

    @classmethod
    def load(cls, path: str) -> Trajectory:
        data = np.load(path)
        snaps = {float(k[3:]): data[k] for k in data.files if k.startswith("D_t")}
        return cls(data["t"], data["phi"], data["n"], snaps)

    def __add__(self, other: Trajectory) -> Trajectory:
        """Concatenate two consecutive runs (the first point of ``other`` is dropped)."""
        return Trajectory(
            np.concatenate([self.t, other.t[1:]]),
            np.concatenate([self.phi, other.phi[1:]]),
            np.concatenate([self.n, other.n[1:]]),
            {**self.snapshots, **other.snapshots},
        )
