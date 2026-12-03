"""Figures in the style of the Supplemental Material (Figs. 5, 12 and 13)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .dynamics import Trajectory
from .model import LandauModel

__all__ = ["plot_time_traces", "plot_polar", "plot_trajectory_3d", "fluctuation_ellipsoid"]

PHI_CENTRE = np.deg2rad(22.5)  # the polar panels span varphi in [-22.5, 67.5] degrees


# ----------------------------------------------------------------- Fig. 5
def plot_time_traces(trajectories: dict[str, Trajectory], axes: Sequence[Axes] | None = None):
    """``R(t)``, ``varphi(t)`` and ``X(t)`` for several runs (Fig. 5)."""
    if axes is None:
        _, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 7))
    for label, tr in trajectories.items():
        for ax, y in zip(axes, (tr.amplitude, tr.phase, tr.X)):
            ax.plot(tr.t, y, label=label, lw=1.4)
    for ax, name in zip(axes, ("$R$", r"$\varphi$", "$X$")):
        ax.set_ylabel(name)
    axes[-1].set_xlabel("$t$")
    axes[0].legend(fontsize=8, ncol=2)
    return axes


# ---------------------------------------------------------------- Fig. 12
def _to_display_angle(phase: np.ndarray) -> np.ndarray:
    """Map varphi in [-22.5, 67.5] deg onto a half disk (doubling the angle)."""
    return 2.0 * (np.asarray(phase) - PHI_CENTRE)


def plot_polar(
    trajectory: Trajectory,
    model: LandauModel,
    equilibrium: np.ndarray,
    ax: Axes,
    norm: Normalize,
    cmap: str = "viridis",
    r_max: float = 5.6,
) -> LineCollection:
    """Trajectory in the ``(R, varphi)`` plane coloured by time (Fig. 12).

    As in the paper the angle is stretched by a factor two, so that the
    range ``-22.5 deg < varphi < 67.5 deg`` fills a half disk.
    """
    theta = _to_display_angle(trajectory.phase)
    r = trajectory.amplitude
    pts = np.column_stack([theta, r])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=cmap, norm=norm, linewidth=1.8)
    lc.set_array(0.5 * (trajectory.t[:-1] + trajectory.t[1:]))
    ax.add_collection(lc)

    hs_phi, _ = model.hidden_state()
    markers = {
        "High-T": ((0.0, 0.0), "purple"),
        "Equilibrium": ((np.hypot(*equilibrium[:2]), np.arctan2(equilibrium[1], equilibrium[0])), "green"),
        "Hidden\nstate": ((np.hypot(*hs_phi[:2]), 0.0), "orange"),
    }
    # label positions (display angle in degrees, radius) chosen to avoid the ticks
    label_pos = {"High-T": (-128.0, 0.9), "Equilibrium": (52.0, 3.9), "Hidden\nstate": (-62.0, 2.6)}
    for label, ((R, phase), color) in markers.items():
        th = _to_display_angle(phase)
        ax.plot(th, R, "o", ms=8, mfc=color, mec="k", zorder=5, clip_on=False)
        lt, lr = label_pos[label]
        ax.text(np.deg2rad(lt), lr, label, ha="center", va="center", fontsize=9)

    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ticks = np.deg2rad([-22.5, 0, 22.5, 45, 67.5])
    ax.set_xticks(_to_display_angle(ticks))
    ax.set_xticklabels([f"{np.rad2deg(x):g}°" for x in ticks])
    ax.set_rlim(0, r_max)
    ax.set_rticks([0, 1, 2, 3, 4, 5])
    ax.set_yticklabels([])
    for rr in range(6):  # radial labels along the upper half of the diameter
        ax.text(np.deg2rad(90), rr, f"{rr}  ", ha="right", va="center", fontsize=10)
    ax.text(np.deg2rad(90), r_max * 0.55, "$R$     ", ha="right", va="center", fontsize=13)
    ax.text(np.deg2rad(-4), r_max * 1.16, r"$\varphi$", fontsize=13, va="center")
    return lc


# ---------------------------------------------------------------- Fig. 13
def fluctuation_ellipsoid(n: np.ndarray, scale: float, resolution: int = 24):
    """Surface of the ellipsoid of the fluctuation matrix ``n_ab``.

    The principal axes are the eigenvectors of ``n``; the semi-axes are
    ``scale * sqrt(lambda_i)`` (standard deviations). Returns the surface
    points ``(x, y, z)`` relative to the centre and, for each point, the
    standard deviation along its direction (used for the colour).
    """
    lam, vec = np.linalg.eigh(n)
    lam = np.clip(lam, 0.0, None)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * resolution), np.linspace(0, np.pi, resolution))
    sphere = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])  # (3, nv, nu)
    local = np.sqrt(lam)[:, None, None] * sphere
    xyz = scale * np.einsum("ij,jab->iab", vec, local)
    sigma = np.sqrt(np.einsum("iab,ij,jab->ab", sphere, np.diag(lam), sphere))
    return xyz, sigma


def plot_trajectory_3d(
    trajectory: Trajectory,
    model: LandauModel,
    equilibrium: np.ndarray,
    ax,
    ellipsoid_times: Sequence[float],
    time_norm: Normalize,
    sigma_norm: Normalize,
    ellipsoid_scale: float = 0.12,
    time_cmap: str = "plasma",
    sigma_cmap: str = "viridis",
    arrow_times: Sequence[float] = (),
):
    """Trajectory in ``(phi_1, phi_2, X)`` with fluctuation ellipsoids (Fig. 13)."""
    p = trajectory.phi
    segs = np.stack([p[:-1], p[1:]], axis=1)
    lc = Line3DCollection(segs, cmap=time_cmap, norm=time_norm, linewidth=1.8)
    lc.set_array(0.5 * (trajectory.t[:-1] + trajectory.t[1:]))
    ax.add_collection3d(lc)

    cmap = plt.get_cmap(sigma_cmap)
    for t in ellipsoid_times:
        i = trajectory.at(t)
        xyz, sigma = fluctuation_ellipsoid(trajectory.n[i], ellipsoid_scale)
        c = p[i][:, None, None]
        ax.plot_surface(*(xyz + c), facecolors=cmap(sigma_norm(sigma)), rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)

    for t in arrow_times:
        i = trajectory.at(t)
        j = min(i + 3, len(p) - 1)
        d = p[j] - p[i]
        d = 0.35 * d / np.linalg.norm(d)
        ax.quiver(*p[i], *d, color="k", arrow_length_ratio=0.9, linewidth=1.5)

    hs_phi, _ = model.hidden_state()
    for label, point, color in (
        ("High-T", np.zeros(3), "purple"),
        ("Equilibrium", equilibrium, "green"),
        ("Hidden\nstate", hs_phi, "orange"),
    ):
        ax.scatter(*point, s=60, c=color, edgecolors="k", depthshade=False, zorder=10)
        ax.text(*(point + np.array([-0.3, 0.0, 0.5])), label, fontsize=9, weight="bold")

    ax.set_xlabel(r"$\phi_1$")
    ax.set_ylabel(r"$\phi_2$")
    ax.set_zlabel("$X$")
    return lc
