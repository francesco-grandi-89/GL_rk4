"""Command-line interface: run one temperature quench.

    python -m gl_rk4 --Tq 4.0 --t-end 15 --out run_Tq4.npz
    python -m gl_rk4 --restart run_Tq4_final.npz --t-end 30 --out run_cont.npz

The trajectory (``t``, ``phi``, ``n``) is written to ``--out``; the final
state is written next to it (``*_final.npz``) and can be used as ``--restart``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .dynamics import GaussianDynamics, MomentumGrid, State, TemperatureQuench
from .model import LandauModel


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m gl_rk4", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--Tq", type=float, default=4.0, help="quench temperature")
    p.add_argument("--Ti", type=float, default=0.025, help="initial temperature")
    p.add_argument("--tau", type=float, default=0.3, help="relaxation time of T(t)")
    p.add_argument("--gamma", type=float, nargs=3, default=(0.35, 0.35, 0.4), metavar=("G1", "G2", "GX"))
    p.add_argument("--K", type=float, nargs=3, default=(5.0, 0.1, 1.7), metavar=("K1", "K2", "KX"))
    p.add_argument("--t-start", type=float, default=-1.0)
    p.add_argument("--t-end", type=float, default=15.0)
    p.add_argument("--dt", type=float, default=5e-4)
    p.add_argument("--nk", type=int, default=1000, help="number of radial k points")
    p.add_argument("--record-every", type=float, default=0.01)
    p.add_argument("--snapshots", type=float, nargs="*", default=(), help="times at which D(k) is stored")
    p.add_argument("--restart", type=Path, help="start from a saved state instead of equilibrium")
    p.add_argument("--out", type=Path, default=Path("trajectory.npz"))
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    model = LandauModel(K=tuple(a.K), gamma=tuple(a.gamma))
    dynamics = GaussianDynamics(model, TemperatureQuench(Ti=a.Ti, Tq=a.Tq, tau=a.tau), MomentumGrid(a.nk))
    if a.restart:
        state = State.load(a.restart)
    else:
        state = replace(dynamics.equilibrium(a.Ti, dt=a.dt), t=a.t_start)
    final, traj = dynamics.run(state, a.t_end, dt=a.dt, record_every=a.record_every, snapshots=a.snapshots)
    traj.save(a.out)
    final_path = a.out.with_name(a.out.stem + "_final.npz")
    final.save(final_path)
    print(f"t = {final.t:.3f}: R = {final.amplitude:.4f}, phase = {final.phase:.4f}, X = {final.phi[2]:.4f}")
    print(f"trajectory -> {a.out}, final state -> {final_path}")


if __name__ == "__main__":
    main()
