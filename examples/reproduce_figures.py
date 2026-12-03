"""Reproduce Figs. 5, 12 and 13 of the Supplemental Material of a
manuscript in preparation.

    python examples/reproduce_figures.py --out figures

Each quench starts from the equilibrium state at Ti = 0.025; trajectories are
cached in ``<out>/data`` so that the figures can be re-styled without
recomputing them (``--recompute`` forces a new run).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from gl_rk4 import GaussianDynamics, LandauModel, TemperatureQuench, Trajectory  # noqa: E402
from gl_rk4.plotting import plot_polar, plot_time_traces, plot_trajectory_3d  # noqa: E402

MODEL = LandauModel()  # parameters of Fig. 5: Gamma_1 = Gamma_2 = 0.35, Gamma_x = 0.4
T_INITIAL, T_START, T_END, DT = 0.025, -1.0, 15.0, 5e-4
QUENCHES = [2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0]


def simulate(Tq: float, data_dir: Path, recompute: bool) -> Trajectory:
    path = data_dir / f"quench_Tq{Tq:.2f}.npz"
    if path.exists() and not recompute:
        return Trajectory.load(path)
    dynamics = GaussianDynamics(MODEL, TemperatureQuench(Ti=T_INITIAL, Tq=Tq, tau=0.3))
    start = replace(dynamics.equilibrium(T_INITIAL), t=T_START)
    _, traj = dynamics.run(start, T_END, dt=DT, record_every=0.01)
    traj.save(path)
    print(f"Tq = {Tq:.2f} done")
    return traj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)

    with Pool(args.workers) as pool:
        runs = pool.starmap(simulate, [(Tq, data, args.recompute) for Tq in QUENCHES])
    traj = dict(zip(QUENCHES, runs))
    equilibrium = traj[QUENCHES[0]].phi[0]

    # Fig. 5: time traces
    axes = plot_time_traces({f"$T_q$={Tq:.2f}": tr for Tq, tr in traj.items()})
    axes[0].figure.tight_layout()
    axes[0].figure.savefig(args.out / "fig5_time_traces.png", dpi=150)

    # Fig. 12: polar trajectories
    norm = Normalize(T_START, T_END)
    fig = plt.figure(figsize=(8.5, 8))
    for i, Tq in enumerate([2.0, 3.0, 3.5, 4.0]):
        ax = fig.add_subplot(2, 2, i + 1, projection="polar")
        lc = plot_polar(traj[Tq], MODEL, equilibrium, ax, norm)
        ax.set_title(f"$T_q$ = {Tq:.2f}", pad=12)
    fig.colorbar(lc, ax=fig.axes, shrink=0.8, label="Time")
    fig.savefig(args.out / "fig12_polar.png", dpi=150, bbox_inches="tight")

    # Fig. 13: three-dimensional trajectory with fluctuation ellipsoids
    tr = traj[4.0]
    ellipsoid_times = [1.6, 2.1, 2.6, 3.1, 3.6, 4.2]
    sigma_max = max(np.sqrt(np.linalg.eigvalsh(tr.n[tr.at(t)]).max()) for t in ellipsoid_times)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    lc = plot_trajectory_3d(
        tr, MODEL, equilibrium, ax, ellipsoid_times,
        time_norm=Normalize(T_START, T_END), sigma_norm=Normalize(0, sigma_max),
        arrow_times=[0.05, 1.3, 2.4, 4.4, 12.0],
    )
    ax.set_xlim(0, 4)
    ax.set_ylim(-1, 4.5)
    ax.set_zlim(0, 8)
    ax.view_init(elev=18, azim=-70)
    fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.02, label="Time")
    sm = plt.cm.ScalarMappable(Normalize(0, sigma_max), "viridis")
    fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.08, label=r"$\sqrt{\lambda}$ (std. dev. of fluctuations)")
    fig.savefig(args.out / "fig13_trajectory_3d.png", dpi=150, bbox_inches="tight")
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
